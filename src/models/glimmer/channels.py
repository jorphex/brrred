"""Stream one production chat delta per native Glimmer draw."""

import codecs
from contextlib import closing, nullcontext
from dataclasses import dataclass
import logging

from src.core.gguf import check
from src.models.glimmer.calls import parse_frame, recipient
from src.models.glimmer.chat import BOS, END, WIDE_CONTEXT

_LOG = logging.getLogger(__name__)
START, MESSAGE = 200022, 200023
EOS, EOM, EOT = END
TEXT = ("user", "self", "commentary")


@dataclass(frozen=True)
class Delta:
    content: str = ""
    reasoning_content: str = ""
    reasoning: bool = False
    call: tuple[str, str] | None = None
    stop: bool = False
    logprob: dict | None = None


def _draws(stream, limit):
    check(type(limit) is int and 0 < limit < WIDE_CONTEXT, "invalid generation limit")
    for count, raw_item in enumerate(stream, 1):
        if isinstance(raw_item, tuple):
            token, lps = raw_item
        else:
            token, lps = raw_item, None
        if type(token) is not int or not 0 <= token < 202048:
            raise RuntimeError("invalid generated token")
        last = count == limit or token in (EOS, EOT)
        # The native iterator checks the terminal reply after its last draw.
        if last and any(True for _ in stream):
            raise RuntimeError("trailing generated tokens")
        yield token, lps, last
        if last:
            return
    raise RuntimeError("incomplete generated token stream")


def _format_logprob(tokenizer, token, lps):
    if lps is None:
        return None
    tok_id, tok_lp = lps[0]
    raw_b = tokenizer.decode([tok_id])
    top = []
    for tid, tlp in lps[1:]:
        tb = tokenizer.decode([tid])
        top.append({"token": tb.decode("utf-8", errors="replace"), "logprob": float(tlp), "bytes": list(tb)})
    return {"token": raw_b.decode("utf-8", errors="replace"), "logprob": float(tok_lp),
            "bytes": list(raw_b), "top_logprobs": top}


def deltas(tokenizer, ids, schemas, limit, *, lenient=False, continue_final=False):
    first = not continue_final
    frame = []
    target = "user" if continue_final else None
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace") if continue_final else None
    stream = iter(ids)
    with closing(stream) if hasattr(stream, "close") else nullcontext():
        for token, lps, last in _draws(stream, limit):
            end = token in END
            stop = token in (EOS, EOT)
            if target is None:
                if end:
                    if not (stop and not frame):
                        if not lenient:
                            check(False, "incomplete assistant header")
                        _LOG.warning("Glimmer incomplete assistant header; discarding %d header tokens", len(frame))
                    delta = Delta(stop=stop)
                elif not first and not frame:
                    if token == START:
                        frame.append(token)
                        delta = Delta(stop=stop)
                    elif lenient:
                        _LOG.warning("Glimmer missing assistant start (got token %d); streaming as content", token)
                        target = "user"
                        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                        text = decoder.decode(tokenizer.decode([token]) if token < BOS else b"", final=last)
                        lp = _format_logprob(tokenizer, token, lps) if token < BOS else None
                        delta = Delta(content=text, stop=stop, logprob=lp)
                    else:
                        check(False, "missing assistant start")
                elif token == MESSAGE:
                    try:
                        target = recipient(tokenizer, frame if first else frame[1:], first=first)
                    except ValueError as exc:
                        if not lenient:
                            raise
                        _LOG.warning("Glimmer invalid recipient header (%s); streaming as content", exc)
                        target = "user"
                        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                        frame.clear()
                    else:
                        if target in TEXT:
                            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                            frame.clear()
                        elif schemas and target in schemas:
                            frame.append(token)
                        elif lenient:
                            if schemas:
                                _LOG.warning("Glimmer unknown tool recipient %r; emitting tool call for client recovery", target)
                                frame.append(token)
                            else:
                                _LOG.warning("Glimmer unexpected tool recipient %r with no tools; streaming as content", target)
                                target = "user"
                                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                                frame.clear()
                        else:
                            check(False, "unknown tool recipient")
                    delta = Delta(stop=stop)
                else:
                    # One start ID and at most one ID per ASCII header byte.
                    if token < BOS and len(frame) < 1 + len(b"assistant to=") + 64:
                        frame.append(token)
                        delta = Delta(stop=stop)
                    elif lenient:
                        _LOG.warning("Glimmer invalid assistant header (token=%d, len=%d); streaming as content",
                                     token, len(frame))
                        target = "user"
                        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                        raw_hdr = [t for t in frame if t < BOS] + ([token] if token < BOS else [])
                        frame.clear()
                        text = decoder.decode(tokenizer.decode(raw_hdr) if raw_hdr else b"", final=last)
                        delta = Delta(content=text, stop=stop)
                    else:
                        check(False, "invalid assistant header")
            elif target in TEXT:
                if not end and token >= BOS:
                    if not lenient:
                        check(False, "unexpected text control marker")
                    _LOG.warning("Glimmer unexpected control token %d in %s channel; skipping", token, target)
                    text = decoder.decode(b"", final=last) if last else ""
                    lp = None
                else:
                    text = decoder.decode(b"" if end else tokenizer.decode([token]), final=end or last)
                    lp = _format_logprob(tokenizer, token, lps) if (target == "user" and not end) else None
                delta = (Delta(content=text, stop=stop, logprob=lp) if target == "user" else
                         Delta(reasoning_content=text, reasoning=not end, stop=stop))
            else:
                if not end and token >= BOS:
                    if not lenient:
                        check(False, "unexpected tool control marker")
                    _LOG.warning("Glimmer unexpected control token %d in tool %s frame; skipping", token, target)
                    delta = Delta(stop=stop)
                else:
                    frame.append(token)
                    call = parse_frame(tokenizer, frame, schemas, first=first, lenient=lenient) if end else None
                    delta = Delta(call=call, stop=stop)
            if end:
                first = False
                frame.clear()
                target = None
            yield delta

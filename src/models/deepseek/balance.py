"""Single-row CPU splits with fixed owner-cache decisions and host mirrors."""

from src.core.gguf import check
from src.models.deepseek.layout import TOP


def dispatch(layer, picks, costs, link, mode, *, shared=0):
    # At least TOP slots guarantee every demand fill can evict an unused
    # expert. Moving hits cannot delay a copy or change the replacement order.
    check(not layer.peers and len(layer.cache) >= TOP and len(picks) == len(set(picks)) == TOP,
          "expected one decode row and at least six local slots without peers")
    check(mode in ("local", "one", "best"), "unknown CPU split")
    routed, timing = layer.route(picks, "pcie", costs, link)
    hits = sum(job.lane == "resident" for _, job in routed)
    fills = timing["fills"]
    fallback = TOP-hits-fills

    def parallel(move):
        # The shared expert consumes the same input and device lane. It can
        # run before routed picks while the CPU and copy lanes are active.
        device = shared+(hits-move)*costs.device
        for n in range(1, fills+1):
            device = max(device, n*costs.load)+costs.device
        return max(device, (fallback+move)*costs.cpu), device

    def ticks(move):
        cpu = fallback+move
        return parallel(move)[0]+(link.activation(1, cpu)+link.sync if cpu else 0)

    if mode == "best":
        move = min(range(hits+1), key=ticks)
    else:
        move = int(mode == "one" and fallback == 0 and hits > 0)
    # The local scheduler emits equal-cost resident jobs first. Keep their
    # original rank slots for ordered summation, including on the host.
    for j in range(move):
        routed[j] = None, routed[j][1]._replace(lane="cpu")
    elapsed, device = parallel(move)
    timing.update(ticks=elapsed, copy_wait_ticks=device-shared-(TOP-fallback-move)*costs.device,
                  cpu_tail_ticks=elapsed-device, moved=move)
    return routed, timing

# brrred — Branding guide

## Name & identity

- **Project name:** `brrred` (lowercase; exactly three consecutive r's).
- **Tagline:** Making AMD GPUs go brrr.
- **Descriptor:** High-performance LLM inference for AMD GPUs.
- **Design:** Three angular parallel wavefronts form an abstract lowercase b, reflecting GPU parallel execution and the three r's. The compact, nearly square symbol has uniform wave thickness and tight, consistent gaps. The typography is squared, monospaced-inspired custom lettering.
- **Affiliation:** brrred is an independent project; the red palette is a nod to AMD. It is not an official AMD logo or an assertion of endorsement.

## Color palette

| Role | Hex | RGB |
|---|---|---|
| brrred Red — symbol | `#EF3038` | 239, 48, 56 |
| Wordmark White | `#F5F5F5` | 245, 245, 245 |
| Recommended dark background (not embedded) | `#0B0B0D` | 11, 11, 13 |

The white wordmark is intended for dark backgrounds. On light backgrounds, use the red symbol alone, or create a dedicated dark-wordmark variant (not included in this package).

## Assets

All six assets have a transparent background. The SVGs contain only vector paths for the visible artwork; no font files or external resources are required.

| Layout | PNG dimensions | SVG viewBox | Recommended use |
|---|---|---|---|
| Symbol | 2048 × 2048 | 320 × 320 | GitHub avatar, app icon, favicon |
| Stacked | 2048 × 1617 | 513 × 405 | README hero, centered presentation |
| Horizontal | 2048 × 593 | 704 × 204 | Documentation header, web navigation |

The six filenames follow the pattern `brrred-final-{symbol,stacked,horizontal}.{png,svg}`.

## Usage

- Prefer SVG for websites and documentation; use PNG where SVG is not supported.
- Preserve the aspect ratio, geometry, wave spacing and colors.
- Leave enough clear space around the logo; the included files have built-in padding.
- At very small sizes, prefer the standalone symbol.
- Don't add glow, shadows, gradients, outlines or distortions.
- Use a dark background for the white wordmark.

## GitHub README example

After extracting these assets to an `assets/branding/` directory relative to the README:

```html
<div align="center">
  <img src="assets/branding/brrred-final-horizontal.svg" alt="brrred" width="480">
</div>
```

For GitHub's light theme, use the standalone red symbol or a dark-background section; the white wordmark alone will have poor contrast.

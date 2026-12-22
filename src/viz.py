"""
Publication figures for the substructure-interpretability section.

Replaces the manuscript's uninterpretable "FP_875 / FP_726 / FP_365" SHAP bar chart
with a panel figure in which every important bit is shown as the actual highlighted
substructure, annotated with its support, odds ratio and matched structural alert.
"""
from __future__ import annotations

import html
import re

from rdkit import Chem
from rdkit.Chem import Draw


def _clean_svg(svg: str) -> str:
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg)
    svg = re.sub(r"<!DOCTYPE[^>]*>", "", svg)
    return svg.strip()


def draw_bit(mol: Chem.Mol, bit: int, bitinfo: dict, size=(240, 200)) -> str:
    """SVG of the circular environment that sets `bit`, highlighted in the molecule."""
    try:
        return _clean_svg(Draw.DrawMorganBit(mol, bit, bitinfo, useSVG=True,
                                             molSize=size))
    except Exception:
        return f'<svg width="{size[0]}" height="{size[1]}"></svg>'


def bit_panel_figure(
    records: list[dict],
    title: str = "Decoded ECFP bits driving the model's toxicity predictions",
    subtitle: str = "",
    n_cols: int = 4,
) -> str:
    """
    records: dicts with keys
        bit, mol (RDKit Mol), bitinfo (dict), fragment (str), alert (str|None),
        support (int), odds_ratio (float), q_value (float), shap (float|None),
        purity (float|None)
    Returns a standalone HTML document (print to PDF, or screenshot, for the paper).
    """
    cards = []
    for r in records:
        svg = draw_bit(r["mol"], r["bit"], r["bitinfo"])
        alert = r.get("alert")
        alert_html = (
            f'<div class="alert hit">{html.escape(alert)}</div>' if alert
            else '<div class="alert miss">no matched alert</div>'
        )
        shap = r.get("shap")
        shap_html = (f'<span class="k">mean |SHAP|</span><span class="v">{shap:.4f}</span>'
                     if shap is not None else "")
        purity = r.get("purity")
        purity_html = (f'<span class="k">bit purity</span><span class="v">{purity:.2f}</span>'
                       if purity is not None else "")
        cards.append(f"""
      <figure class="card">
        <div class="svgwrap">{svg}</div>
        <figcaption>
          <div class="bitid">FP_{r['bit']}</div>
          <code class="frag">{html.escape(r.get('fragment',''))}</code>
          {alert_html}
          <div class="stats">
            <span class="k">support</span><span class="v">{r['support']}</span>
            <span class="k">odds ratio</span><span class="v">{r['odds_ratio']:.2f}</span>
            <span class="k">q-value</span><span class="v">{r['q_value']:.2e}</span>
            {shap_html}{purity_html}
          </div>
        </figcaption>
      </figure>""")

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
  :root {{ --ink:#14213d; --muted:#5b6478; --line:#dfe3ec; --hit:#0b7285; --miss:#9aa3b2; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:32px 36px; background:#fff; color:var(--ink);
    font:14px/1.5 "Charter","Georgia",serif; -webkit-font-smoothing:antialiased; }}
  h1 {{ font-size:19px; margin:0 0 4px; letter-spacing:-0.01em; }}
  .sub {{ color:var(--muted); font-size:13px; margin:0 0 24px; max-width:60em; }}
  .grid {{ display:grid; grid-template-columns:repeat({n_cols},1fr); gap:18px; }}
  .card {{ margin:0; border:1px solid var(--line); border-radius:6px; overflow:hidden;
    background:#fff; display:flex; flex-direction:column; }}
  .svgwrap {{ display:flex; align-items:center; justify-content:center;
    background:#fbfcfe; border-bottom:1px solid var(--line); padding:4px; }}
  .svgwrap svg {{ max-width:100%; height:auto; display:block; }}
  figcaption {{ padding:10px 12px 12px; }}
  .bitid {{ font:600 12px/1 ui-monospace,SFMono-Regular,Menlo,monospace;
    letter-spacing:0.04em; color:var(--ink); margin-bottom:6px; }}
  .frag {{ display:block; font:11px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;
    color:var(--muted); word-break:break-all; margin-bottom:8px; }}
  .alert {{ display:inline-block; font-size:11px; padding:2px 7px; border-radius:99px;
    margin-bottom:8px; font-family:system-ui,sans-serif; }}
  .alert.hit {{ background:#e3f2f5; color:var(--hit); border:1px solid #bfe0e6; }}
  .alert.miss {{ background:#f4f5f8; color:var(--miss); border:1px solid var(--line); }}
  .stats {{ display:grid; grid-template-columns:auto auto; gap:2px 10px;
    font-family:system-ui,sans-serif; font-size:11px; }}
  .k {{ color:var(--muted); }}
  .v {{ text-align:right; font-variant-numeric:tabular-nums; font-weight:600; }}
  @media print {{ body {{ padding:0; }} .card {{ break-inside:avoid; }} }}
</style></head><body>
  <h1>{html.escape(title)}</h1>
  <p class="sub">{html.escape(subtitle)}</p>
  <div class="grid">{''.join(cards)}</div>
</body></html>"""

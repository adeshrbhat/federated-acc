"""Visualisations of simulated clients and measured training events."""
import re
from html import escape


class Training:
    def __init__(self, count):
        self.count = count
        self.active = self.done = 0
        self.round = "Preparing"
        self.metrics = ""
        self.stage = "Loading data"

    def update(self, line):
        if m := re.search(r"ROUND (\d+/\d+)", line):
            self.round = "Round " + m[1]
            self.active = self.done = 0
            self.stage = "Starting round"
        elif m := re.search(r"\[Client (\d+)/(\d+)\]", line):
            self.active = int(m[1])
            self.stage = f"Training client {self.active:02}"
        elif m := re.search(r"\[Client (\d+)\].*MAE=", line):
            self.done = int(m[1])
            self.active = 0
            self.stage = f"{self.done} / {self.count} trained"
        elif "[SECURE AGGREGATION]" in line:
            self.stage = "Aggregation checked"
        elif "[GLOBAL TEST]" in line:
            self.metrics = line.split("[GLOBAL TEST]")[-1].strip().replace("R2=", "R² ")
            self.stage = "Global evaluation"
        else:
            return False
        return True


def network(run=None, status=None, motion=True):
    demo = run is None
    count = 10 if demo else run.count
    label = "Demo" if demo else status or "Live training"
    detail = "10 simulated vehicles" if demo else f"{run.round} · {run.stage}"
    art = []
    for i in range(count):
        left = i < (count+1)//2
        n = (count+1)//2 if left else count//2
        j = i if left else i-(count+1)//2
        x, y = (32 if left else 630), 144+(j-(n-1)/2)*54
        start, end = (150,318) if left else (630,462)
        active = motion and not status and (demo or run.active == i+1)
        color = ("#55e5dd" if left else "#b298ff") if demo else (
            "#55e5dd" if i < run.done else "#b298ff" if active else "#8397b5")
        path = f"M{start} {y} C{250 if left else 530} {y} {250 if left else 530} {144+j*6-12} {end} {144+j*6-12}"
        art.append(f'<path d="{path}" stroke="{color}" opacity=".34"/>')
        if active:
            art.append(f'<path class="signal" style="animation-delay:-{i*.37}s" d="{path}" stroke="{color}" stroke-width="3" pathLength="100"/>')
        art.append(f'<g transform="translate({x} {y-18})"><rect width="118" height="36" rx="10" fill="#101f38" stroke="{color}" stroke-opacity=".55"/><path transform="translate(13 10)" stroke="{color}" stroke-width="1.6" d="M1 14V8L4 1H18L21 8V14Z M2 8H20 M4 11H7 M15 11H18 M4 14V17 M18 14V17"/><text x="44" y="23" fill="{color}" font-size="14">V {i+1:02}</text><circle cx="102" cy="18" r="3" fill="{color}"/></g>')
    layers = [[(x,144+(i-(n-1)/2)*16) for i in range(n)] for x,n in [(354,3),(378,5),(402,4),(426,2)]]
    for a,b in zip(layers,layers[1:]):
        art.extend(f'<path d="M{x} {y}L{u} {v}" stroke="#8ca7ff" opacity=".52"/>' for x,y in a for u,v in b)
    for k,layer in enumerate(layers):
        art.extend(f'<circle cx="{x}" cy="{y}" r="4" fill="{["#57e6de","#81ceff","#b295ff","#efe6ff"][k]}"/>' for x,y in layer)
    note = "Model updates travel to the cloud. The global model returns to each client." if demo else run.metrics or "Awaiting the first global evaluation"
    return f"""<div class="network"><div class="nethead"><b>{label}</b><span>{escape(detail)}</span></div>
<svg viewBox="0 0 780 290" role="img" aria-label="Simulated vehicle clients connected to the global neural network" fill="none" font-family="monospace">
<circle cx="390" cy="144" r="99" stroke="#344467" stroke-dasharray="2 6"/>
<circle cx="390" cy="144" r="82" stroke="#47648b"/><circle cx="390" cy="144" r="71" fill="#122546" stroke="#77dcd9"/>
<path d="M380 43a7 7 0 0 1 0-14a11 11 0 0 1 21 3a6 6 0 0 1 0 11Z M390 44V70" stroke="#91dfff" stroke-width="2"/>
{''.join(art)}<text x="390" y="269" text-anchor="middle" fill="#acc9ee" font-size="14" letter-spacing="2">GLOBAL MODEL</text></svg>
<div class="netfoot">{escape(note)}</div></div>"""


def road(current, predicted, motion):
    scale = 440/max(1,current,predicted)
    cars = []
    for x, color, cls in [(50,"#55e5dd",""),(145+max(0,predicted)*scale,"#b398ff","lead" if motion else "")]:
        cars.append(f'<g transform="translate({x} 28)"><g class="{cls}" style="--start:{(current-max(0,predicted))*scale}px"><rect width="80" height="40" rx="12" fill="{color}"/><rect x="15" y="4" width="43" height="32" rx="8" fill="#142941"/><path stroke="{color}" stroke-width="3" d="M24 4V36M49 4V36"/><path d="M76 7v8m0 10v8" stroke="white" stroke-width="4"/></g></g>')
    return '<div class="network"><svg viewBox="0 0 720 96"><path d="M0 10H720M0 86H720" stroke="#627ea0" stroke-dasharray="18 12"/>'+''.join(cars)+'</svg><div class="netfoot">Illustration · Cyan follows violet · Current gap → one-second forecast</div></div>'

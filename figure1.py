"""Reconstruct the timing comparison from experimental summaries."""
import csv
import json
from pathlib import Path
from statistics import median
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

def records(name):
    with open(name, newline='') as stream:
        return list(csv.DictReader(stream))

pairs = records('workshop/scan30/stage3000_comparison.csv')
full = next(float(r['learned']) for r in pairs
            if r['policy']=='all' and r['stage']=='submit_absolute')
runs = records('workshop/scale43/suffix_worlds.csv')
times = [float(r['submit_ms']) for r in runs if r['runtime']=='retain'
         and r['policy']!='Matched oracle' and r['conflict']=='1' and r['submit_ms']]
if not times:
    raise ValueError('No observed commit under suffix reuse')
grid = json.loads(Path('explore13/scan30/gates.json').read_text())['points']
short=median(times)
i=next((j for j,r in enumerate(grid) if r['raw']['X']['success']), None)
lo=min(1250,short-150,full-150)
hi=max(3250,full+350,short+350,grid[i]['ms']+180 if i is not None else 0)
def x(t):
    return 195+475*(t-lo)/(hi-lo)

c=Canvas('figure1.pdf',pagesize=(710,210))
c.setFont('Helvetica',10)
for ms in range(int(lo//500+1)*500,int(hi)+1,500):
    c.setStrokeColor(HexColor('#DBE3ED'))
    c.line(x(ms),40,x(ms),167)
    c.drawCentredString(x(ms),25,f'{ms:,}')
c.drawCentredString(430,8,'Elapsed time (ms)')
c.setDash(3,3)
c.setStrokeColor(HexColor('#4B5563'))
c.line(x(2250),40,x(2250),178)
c.setDash()
c.drawCentredString(x(2250),185,'2,250 ms deadline')
for y,value,title,color in [(147,short,'Suffix reuse: commit','#00776C'),(102,full,'Full regeneration: commit','#2452A3')]:
    c.setFillColor(HexColor('#192636'))
    c.drawRightString(178,y-3,title)
    c.setFillColor(HexColor(color))
    c.circle(x(value),y,5,fill=1,stroke=0)
    c.drawString(x(value)+9,y-3,f'{value:,.0f} ms')
c.setFillColor(HexColor('#192636'))
c.drawRightString(178,55,'First interrupt-and-rebuild success')
if i is not None and i>0:
    a,b=grid[i-1]['ms'],grid[i]['ms']
    c.setStrokeColor(HexColor('#B65521'))
    c.setLineWidth(6)
    c.line(x(a),58,x(b),58)
    c.drawCentredString(x((a+b)/2),68,f'{a:,} to {b:,} ms')
else:
    c.drawString(220,55,'Transition outside the scanned range')
c.save()

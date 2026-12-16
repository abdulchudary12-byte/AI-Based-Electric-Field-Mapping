"""Game-style demo:  python -m streamlit run app_game.py
Needs efield_ai.py and outputs/efield_model.pt in the same folder.

More than 4 charges: the Poisson equation is linear, so charges are split into
groups of up to 4, the model predicts each group, and the potentials are added.
"""
# WORDS YOU WILL SEE IN THIS FILE
# JSON: a simple text format for storing data as names and values, for example
#       {"name": "Charge 1", "x": 0.3, "q": 0.9}
#       Python and JavaScript can both read it, so we use it to pass data between them.
# Streamlit: a Python library that turns a script into a web page.
# HTML = the parts of a page, CSS = how they look, JavaScript = how they move.
# Tensor: PyTorch's name for a table (array) of numbers.
import json  # read and write JSON files
import os  # work with folders and file paths
import time  # measure how long things take

import numpy as np  # maths with arrays
import streamlit as st  # builds the web app
import streamlit.components.v1 as components  # lets us use our own HTML/JavaScript inside the app
import torch  # PyTorch, runs the AI model

import efield_ai as ea  # our main project file: solver and AI model

MAXQ = 16  # most charges the user can add
st.set_page_config(page_title="Field Arena", layout="wide")  # browser tab title and wide layout
st.markdown("""<style>  /* start of the page styling (CSS) */
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;700&display=swap');  /* load the game-like font */
.stApp{background:radial-gradient(circle at 60% 0%,#2b1a5e,#0d0a26 65%);color:#e8e6ff}  /* purple gradient background and light text */
[data-testid="stSidebar"]{background:#140f35;border-right:2px solid #7b5cff}  /* dark sidebar with a neon border */
[data-testid="stHeader"]{background:transparent}  /* transparent top bar */
h1,h2,h3{font-family:'Chakra Petch',sans-serif!important;color:#fff!important}  /* heading font and colour */
.stApp label,.stApp p{color:#e8e6ff}  /* colour of labels and paragraphs */
.stButton button{background:#ff3d8b;border:0;width:100%;box-shadow:0 4px 0 #99204f}  /* pink 3D-looking buttons */
</style>""", unsafe_allow_html=True)  # end of styling


# Loading the model is slow. "Cache" means do it once and reuse it.
@st.cache_resource  # load only once, not on every click
def load():  # function that prepares the two "brains"
    return ea.load_surrogate(), ea.PoissonSolver()  # the trained AI model and the physics solver


sur, solver = load()  # run it
# Streamlit runs this whole file again after every click or slider move.
# session_state is its memory, so your values are not lost each time.
ss = st.session_state  # memory that survives between reruns

# keep every charge's settings, even when its sliders are hidden
rng0 = np.random.default_rng(7)  # fixed random seed: same starting layout every time
for i in range(MAXQ):  # for each possible charge
    x, y = rng0.uniform(ea.POS_LO, ea.POS_HI, 2)  # pick a random starting position
    for key, val in ((f"x{i}", x), (f"y{i}", y), (f"q{i}", 0.8 if i % 2 == 0 else -0.8)):  # names and values for x, y and charge (signs alternate)
        ss[key] = ss.get(key, round(float(val), 2))  # keep the user's value if it exists, else use the default


page = st.sidebar.radio("Page", ["Arena", "About"])  # menu to switch between pages
ss["n"] = ss.get("n", 4)  # number of charges, 4 at the start

if page == "About":  # if the About page is chosen
    st.title("About this project")  # page title
    st.subheader("AI-Based Real-Time Electric Field Mapping and Optimal Charge Configuration")  # project name
    st.markdown("""
**Made by:** Abdul Rehman

**Class:** BSCS, 1st Semester, Section A

**University:** University of South Asia

**Course:** Applied Physics project, Fall 2026

Electric fields are invisible. This project makes them visible: you place charges
inside a grounded box and see the potential and field lines. A physics solver
gives the reference answer, and a neural network trained on solver data predicts it.

**Built with:** Python, NumPy, SciPy, PyTorch and Streamlit.
""")  # end of the About text
    st.stop()  # stop here so the arena is not drawn


def shuffle():  # runs when the Shuffle button is clicked
    r = np.random.default_rng()  # new random generator
    for i in range(MAXQ):  # for every charge
        ss[f"x{i}"] = round(float(r.uniform(ea.POS_LO, ea.POS_HI)), 2)  # random x
        ss[f"y{i}"] = round(float(r.uniform(ea.POS_LO, ea.POS_HI)), 2)  # random y
        ss[f"q{i}"] = round(float(r.uniform(0.3, 1.0) * r.choice([-1, 1])), 2)  # random strength (0.3 to 1) with random sign


st.title("⚡ Field Arena")  # main title
with st.sidebar:  # everything below goes in the sidebar
    st.header("Your charges")  # sidebar heading
    n = st.slider("How many charges", 1, MAXQ, key="n")  # slider for the number of charges
    st.button("🎲 Shuffle the arena", on_click=shuffle)  # shuffle button
    for i in range(n):  # for each active charge
        with st.expander(f"Charge {i + 1}"):  # a collapsible box for it
            st.slider("x", ea.POS_LO, ea.POS_HI, step=0.01, key=f"x{i}")  # x position slider
            st.slider("y", ea.POS_LO, ea.POS_HI, step=0.01, key=f"y{i}")  # y position slider
            st.slider("value (±)", -1.0, 1.0, step=0.01, key=f"q{i}")  # charge value slider (positive or negative)

# pack charges into groups of 4 (unused slots have q = 0)
# The AI learned with up to 4 charges. For more, we make groups of 4,
# predict each group and add the results. This is called superposition.
groups = (n + ea.KMAX - 1) // ea.KMAX  # how many groups of 4 are needed (rounded up)
pos = torch.full((groups * ea.KMAX, 2), 0.5)  # positions table, unused places sit in the middle
q = torch.zeros(groups * ea.KMAX)  # charge values, unused places are zero
for i in range(n):  # for each active charge
    pos[i] = torch.tensor([ss[f"x{i}"], ss[f"y{i}"]])  # store its position
    q[i] = ss[f"q{i}"]  # store its value
P, Q = pos.reshape(groups, ea.KMAX, 2), q.reshape(groups, ea.KMAX)  # reshape into groups of 4 for the model

# Now the same problem is solved twice: by the AI and by the physics solver,
# so we can compare their answers and their times.
with torch.no_grad():  # no training here, so skip gradient tracking
    t0 = time.perf_counter()  # start the timer
    V_ai = sur(P, Q).sum(0)  # AI predicts each group, then add them (superposition)
    t_ai = (time.perf_counter() - t0) * 1e3  # AI time in milliseconds
t0 = time.perf_counter()  # start the timer again
V_true = torch.tensor(ea.solve_config(solver, P, Q).sum(0)).float()  # physics solver gives the reference potential
t_s = (time.perf_counter() - t0) * 1e3  # solver time in milliseconds
err = float((V_ai - V_true).norm() / V_true.norm().clamp_min(1e-9)) * 100  # how different the AI is from the solver, in percent


def pack(V):  # prepares one result for the browser
    ex, ey = ea.efield(V[None])  # electric field E from the potential V
    return {k: np.round(a.numpy(), 4).tolist() for k, a in (("V", V), ("ex", ex[0]), ("ey", ey[0]))}  # round the numbers and turn them into lists


# A "dictionary" holds names and values. Here it collects everything the
# drawing code needs. It is sent to the browser as JSON.
data = {"ai": pack(V_ai), "true": pack(V_true),  # send both AI and solver results
        "q": [[float(pos[i, 0]), float(pos[i, 1]), float(q[i])] for i in range(n)]}  # also send each charge's x, y and value

# Python cannot animate the page smoothly by itself, so the next long text is a
# small web page (HTML, CSS, JavaScript) that does the animation in your browser.
HTML = """<!doctype html><meta charset="utf-8">  <!-- the drawing page starts here -->
<style>  <!-- styles for that page -->
body{margin:0;font-family:'Chakra Petch',sans-serif;color:#e8e6ff;background:#0d0a26}  /* page font and colours */
.row{display:flex;flex-wrap:wrap;gap:14px}  /* put panels in a row, wrap on small screens */
.box{flex:1 1 360px;max-width:560px}  /* size of each panel */
canvas{width:100%;border:2px solid #7b5cff;border-radius:14px;box-shadow:0 0 24px #7b5cff66;background:#0b0820;touch-action:none}  /* neon border around drawing areas */
button{font:700 16px 'Chakra Petch',sans-serif;background:#2ee6d6;color:#10102a;border:0;border-radius:8px;padding:8px 16px;margin:0 8px 10px 0;cursor:pointer}  /* style of the buttons */
.compare #box3{flex-basis:100%}  /* in comparison mode the 3D panel gets its own row */
</style>  <!-- end of styles -->
<link href="https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;700&display=swap" rel="stylesheet">  <!-- load the font -->
<button id="cmp">Show side by side</button><button id="src">Showing: AI prediction</button><button id="run">Pause</button>  <!-- the three buttons: compare, source, pause -->
<div class="row">  <!-- row holding the panels -->
<div class="box"><h3 id="ha">Arena (grab a charge and move it)</h3><canvas id="a" width="600" height="600"></canvas></div>  <!-- top-view arena -->
<div class="box" id="boxc" style="display:none"><h3>Physics solver</h3><canvas id="c" width="600" height="600"></canvas></div>  <!-- solver arena, hidden at first -->
<div class="box" id="box3"><h3>3D potential (drag to spin and tilt)</h3><canvas id="b" width="600" height="600"></canvas></div>  <!-- 3D view -->
</div>  <!-- end of the row -->
<script>  // JavaScript starts: this animates the drawing
// D holds the data received from Python. A "canvas" is a blank area of the page
// that JavaScript draws on. The screen is redrawn many times each second.
const G=__G__, LO=__LO__, HI=__HI__, S=600;  // grid size, allowed charge limits, canvas size
let D=null, held=null, truth=false;  // received data, dragged charge, which source is shown
const ca_=document.getElementById('a'), A=ca_.getContext('2d'), cb=document.getElementById('b'), B=cb.getContext('2d');  // the arena canvas and the 3D canvas with their drawing tools
let F, run=!matchMedia('(prefers-reduced-motion: reduce)').matches, t=0, ang=0.6, el=0.55, drag=null, max=1;  // animation state: running, time, 3D angles, mouse drag, colour scale
const cc_=document.getElementById('c'), C=cc_.getContext('2d');  // the second (solver) canvas
const mk=()=>{const heat=document.createElement('canvas'), trail=document.createElement('canvas');  // makes one "view": a colour image and a line layer
  heat.width=heat.height=G; trail.width=trail.height=S; return {heat,trail,T:trail.getContext('2d'),parts:[],F:null};};  // set their sizes; each view has its own particles and data
const views=[mk(),mk()]; let heat, trail, T, compare=false;  // view 0 is the main one, view 1 is for comparison
const use=v=>({heat,trail,T,parts,F}=v);  // switch the drawing to a chosen view
function col(v){const k=Math.sign(v)*Math.sqrt(Math.min(Math.abs(v)/max,1)), c=k>0?[255,61,139]:[46,230,214], a=Math.abs(k);  // turns a potential value into a colour strength
  return [16,12,45].map((b,i)=>Math.round(b+(c[i]-b)*a));}  // mix from dark to pink (positive) or cyan (negative)
function paint(){  // draws the coloured background
  max=Math.max(...D.true.V.flat().map(Math.abs))*0.85||1;  // colour scale taken from the solver result
  const h=heat.getContext('2d'), im=h.createImageData(G,G);  // a tiny image, one pixel per grid point
  for(let r=0;r<G;r++)for(let c=0;c<G;c++)im.data.set([...col(F.V[G-1-r][c]),255],(r*G+c)*4);  // colour every pixel (flipped so y points up)
  h.putImageData(im,0,0); T.drawImage(heat,0,0,S,S);  // stretch the image onto the line layer
  for(let k=0;k<30;k++)step();  // run 30 steps so lines are visible at once
}  // end of paint
function at(M,x,y){const u=x*(G-1),v=y*(G-1),i=Math.min(u|0,G-2),j=Math.min(v|0,G-2),a=u-i,b=v-j;  // reads a value between grid points
  return (M[j][i]*(1-a)+M[j][i+1]*a)*(1-b)+(M[j+1][i]*(1-a)+M[j+1][i+1]*a)*b;}  // by blending the four nearest points
let plus=[];  // list of positive charges
function spawn(p){  // places a particle at a new start point
  if(plus.length&&Math.random()<0.6){const c=plus[Math.random()*plus.length|0], w=Math.random()*6.283;  // often start beside a positive charge
    p.x=c[0]+0.03*Math.cos(w); p.y=c[1]+0.03*Math.sin(w);}  // on a small circle around it
  else{p.x=Math.random(); p.y=Math.random();}  // otherwise start anywhere
  p.life=40+Math.random()*120; return p;}  // give it a random lifetime
let parts=[];  // the moving particles that draw the lines
// The moving lines are 700 tiny dots. Each dot follows the electric field and
// leaves a fading trail, which looks like a field line.
function step(){  // moves all particles one step
  T.globalAlpha=0.16; T.drawImage(heat,0,0,S,S); T.globalAlpha=1;  // fade old lines so they leave trails
  T.strokeStyle='#ffffffcc'; T.lineWidth=1.4; T.beginPath();  // white thin line
  for(const p of parts){  // for each particle
    const ex=at(F.ex,p.x,p.y), ey=at(F.ey,p.x,p.y), m=Math.hypot(ex,ey)+1e-9, s=0.002+0.004*Math.min(m,1);  // field at its position, its strength and step size
    const x=p.x+ex/m*s, y=p.y+ey/m*s;  // move in the field direction
    T.moveTo(p.x*S,(1-p.y)*S); T.lineTo(x*S,(1-y)*S); p.x=x; p.y=y;  // draw the small line segment and save the new position
    const hit=D.q.some(c=>c[2]<0&&Math.hypot(x-c[0],y-c[1])<0.02);  // has it reached a negative charge?
    if(--p.life<0||x<0||x>1||y<0||y>1||hit)spawn(p);  // if old, outside or absorbed, start again
  }  // end of loop
  T.stroke();  // draw all segments
}  // end of step
function arena(A){  // draws one arena on screen
  A.drawImage(trail,0,0);  // first the field lines
  D.q.forEach((c,i)=>{const x=c[0]*S,y=(1-c[1])*S,col_=c[2]>=0?'#ff3d8b':'#2ee6d6';  // then each charge: position and colour
    A.beginPath(); A.arc(x,y,13+3*Math.sin(t/12+i),0,6.283); A.fillStyle=col_; A.shadowColor=col_; A.shadowBlur=25; A.fill(); A.shadowBlur=0;  // glowing circle that pulses
    A.fillStyle='#10102a'; A.font='700 18px sans-serif'; A.textAlign='center'; A.textBaseline='middle'; A.fillText(c[2]>=0?'+':'−',x,y);  // plus or minus sign
    if(i===held){A.fillStyle='#fff'; A.fillText('x '+c[0].toFixed(2)+'  y '+c[1].toFixed(2),x,y-32);}});  // show coordinates while dragging
}  // end of arena
// The "3D" picture is drawn on a flat canvas: the height of each point is its
// potential, and maths with sine and cosine rotates it.
function surface(){  // draws the 3D surface
  B.clearRect(0,0,S,S);  // clear the old picture
  const ca=Math.cos(ang), sa=Math.sin(ang), ce=Math.cos(el), se=Math.sin(el);  // sine and cosine of the spin and tilt angles
  const pr=(x,y,v)=>{const X=x-0.5,Z=y-0.5,h=Math.max(-1,Math.min(1,v/max))*0.28;  // turns a 3D point into a screen point; height = potential
    const d=X*sa+Z*ca;  // depth after spinning
    return [300+390*(X*ca-Z*sa), 300+390*(d*se-h*ce), d*ce+h*se];};  // screen x, screen y and distance used for ordering
  const P=F.V.map((row,j)=>row.map((v,i)=>pr(i/(G-1),j/(G-1),v))), quads=[];  // project every grid point
  for(let j=0;j<G-1;j++)for(let i=0;i<G-1;i++){  // for every small square of the grid
    const q=[P[j][i],P[j][i+1],P[j+1][i+1],P[j+1][i]];  // its four corners
    quads.push([q.reduce((s,p)=>s+p[2],0),q,(F.V[j][i]+F.V[j+1][i+1])/2]);}  // save its depth, corners and colour value
  quads.sort((a,b)=>a[0]-b[0]);  // sort so far squares are drawn first
  for(const [,q,v] of quads){B.beginPath(); q.forEach((p,k)=>k?B.lineTo(p[0],p[1]):B.moveTo(p[0],p[1])); B.closePath();  // draw the outline of each square
    B.fillStyle=`rgb(${col(v)})`; B.fill(); B.strokeStyle='#9d8cff55'; B.stroke();}  // fill it and add grid lines
}  // end of surface
function frame(){ if(run){t++; if(drag===null)ang+=0.004; }  // one animation frame: advance time and auto-spin
  for(const [v,ctx] of compare?[[views[1],C],[views[0],A]]:[[views[0],A]]){use(v); if(run)step(); arena(ctx);}  // update and draw each visible arena
  surface(); requestAnimationFrame(frame);}  // draw 3D, then ask for the next frame
cb.onpointerdown=e=>{drag=[e.clientX,e.clientY]; cb.setPointerCapture(e.pointerId);};  // mouse pressed on 3D: start dragging
cb.onpointermove=e=>{if(drag){ang+=(e.clientX-drag[0])*0.01;  // sideways movement spins
  el=Math.max(0,Math.min(1.55,el+(e.clientY-drag[1])*0.008)); drag=[e.clientX,e.clientY];}};  // up and down movement tilts
cb.onpointerup=cb.onpointercancel=()=>drag=null;  // mouse released: stop dragging
const where=e=>{const r=e.target.getBoundingClientRect(); return [(e.clientX-r.left)/r.width, 1-(e.clientY-r.top)/r.height];};  // mouse position on a canvas, from 0 to 1
// When you drop a charge, the browser sends a message to Python with its new
// position. Python recalculates and sends new data back.
const send=(type,data)=>parent.postMessage({isStreamlitMessage:true,type:type,...data},'*');  // sends a message back to Streamlit
for(const cv of [ca_,cc_]){  // same mouse controls for both arenas
cv.onpointerdown=e=>{const [x,y]=where(e); let best=0.06;  // mouse pressed: look for a nearby charge
  D.q.forEach((c,i)=>{const d=Math.hypot(x-c[0],y-c[1]); if(d<best){best=d; held=i;}});  // pick the closest one
  if(held!==null)cv.setPointerCapture(e.pointerId);};  // keep receiving the mouse while dragging
cv.onpointermove=e=>{if(held===null)return; const [x,y]=where(e), c=D.q[held];  // while dragging
  c[0]=Math.max(LO,Math.min(HI,x)); c[1]=Math.max(LO,Math.min(HI,y));};  // move the charge but keep it inside the limits
cv.onpointerup=cv.onpointercancel=()=>{if(held===null)return; const c=D.q[held];  // on release
  send('streamlit:setComponentValue',{value:{i:held,x:c[0],y:c[1],at:Date.now()},dataType:'json'}); held=null;};  // send the new position to Python
}  // end of arena controls
function show(){  // redraws after new data or a button click
  views[0].F=truth&&!compare?D.true:D.ai; views[1].F=D.true;  // choose which data each view shows
  for(const v of compare?[views[1],views[0]]:[views[0]]){use(v); paint();}  // repaint the visible views
  document.getElementById('src').textContent='Showing: '+(truth?'physics solver':'AI prediction');  // update the button text
}  // end of show
document.getElementById('cmp').onclick=e=>{compare=!compare;  // side-by-side button
  e.target.textContent=compare?'Show single view':'Show side by side';  // change its text
  document.getElementById('boxc').style.display=compare?'':'none';  // show or hide the solver panel
  document.getElementById('src').style.display=compare?'none':'';  // hide the source button when comparing
  document.getElementById('ha').textContent=compare?'AI prediction':'Arena (grab a charge and move it)';  // rename the first panel
  document.querySelector('.row').classList.toggle('compare',compare); show();};  // adjust the layout and redraw
new ResizeObserver(()=>send('streamlit:setFrameHeight',{height:document.body.scrollHeight+20})).observe(document.body);  // tell Streamlit how tall the page is
document.getElementById('src').onclick=()=>{truth=!truth; show();};  // switch between AI and solver
document.getElementById('run').onclick=e=>{run=!run; e.target.textContent=run?'Pause':'Play';};  // pause or play
if(!run)document.getElementById('run').textContent='Play';  // correct label if animation starts paused
addEventListener('message',e=>{if(e.data.type!=='streamlit:render')return;  // runs when Python sends data
  const first=!D; D=e.data.args.data; plus=D.q.filter(c=>c[2]>0); held=null;  // save it and find positive charges
  if(first)for(const v of views)v.parts=Array.from({length:700},()=>spawn({}));  // first time only: create the particles
  show(); if(first)frame();});  // draw, and start the animation loop once
send('streamlit:componentReady',{apiVersion:1});  // tell Streamlit the page is ready
</script>  <!-- end of JavaScript -->
""".replace("__G__", str(ea.G)).replace("__LO__", str(ea.POS_LO)).replace("__HI__", str(ea.POS_HI))  # put the real settings into the page text

# Streamlit needs the page in a folder so it can send drag positions back to Python
COMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "field_component")  # folder next to this file for the drawing page
os.makedirs(COMP_DIR, exist_ok=True)  # create it if missing
with open(os.path.join(COMP_DIR, "index.html"), "w", encoding="utf-8") as f:  # open the page file
    f.write(HTML)  # save the HTML into it
arena = components.declare_component("field_arena", path=COMP_DIR)  # register it as a Streamlit component


def moved():  # runs when a charge was dragged
    m = st.session_state["field"]  # read what the browser sent
    if m:  # if there is something
        ss[f"x{m['i']}"] = round(float(m["x"]), 2)  # update the x slider
        ss[f"y{m['i']}"] = round(float(m["y"]), 2)  # update the y slider


a, b, c = st.columns(3)  # three columns for the scores
a.metric("AI error vs solver", f"{err:.2f} %")  # AI error
b.metric("AI time", f"{t_ai:.1f} ms")  # AI time
c.metric("Solver time", f"{t_s:.2f} ms")  # solver time

arena(data=data, key="field", on_change=moved, default=None)  # show the animated arena

st.header("About the experiment")  # heading
st.write("Charges sit inside a grounded square box. The potential follows the Poisson "  # short explanation shown to the reader
         "equation and the field is its negative gradient. A finite-difference solver "  # second part of the sentence
         "gives the reference answer and a neural network predicts it.")  # third part

# results.json is the file efield_ai.py saves after training. It stores the test
# errors, speeds and optimiser results in JSON format. json.load reads it into a
# Python dictionary. If there is no file, a general sentence is shown instead.
try:  # try to read saved test results
    with open(os.path.join(ea.OUT_DIR, "results.json")) as f:  # open the results file
        acc = f"On new test cases its average error in potential was {json.load(f)['eval']['rel_V_mean'] * 100:.1f}%."  # build a sentence with the real AI error
except (OSError, KeyError, ValueError):  # if the file is missing or different
    acc = "The error for the current setup is shown above the arena."  # use a general sentence

st.header("Questions and answers")  # heading for questions
for question, answer in [  # go through each question and answer
    ("What is an electric field?", "The force per unit positive charge at each point. Lines point away from positive charges and towards negative ones."),  # Q: electric field
    ("Which equation do you solve?", "The Poisson equation, -∇²V = ρ, with ε₀ = 1. Then E = -∇V."),  # Q: equation
    ("Why is V zero at the walls?", "The box is a grounded conductor, so its potential is zero."),  # Q: walls
    ("How does the solver work?", "It splits the box into a 32 × 32 grid and solves the resulting linear equations with a sparse direct method."),  # Q: solver
    ("What does the AI do?", "A small convolutional neural network takes the charge map and predicts the potential map. " + acc),  # Q: AI model
    ("Why use AI if the solver is faster?", "For this small 2-D problem it is not needed. The project tests a method meant for costlier simulations."),  # Q: why AI
    ("Is the loss physics-informed?", "It compares both potential and field with solver data. It does not check the Poisson equation directly."),  # Q: loss function
    ("How can 16 charges work if training used 4?", "The equation is linear. The charges are split into groups of 4 and the predicted potentials are added (superposition)."),  # Q: more than 4 charges
    ("Is the 3D view a real 3-D simulation?", "No. It shows the 2-D potential as height: hills are positive and valleys negative."),  # Q: 3D view
    ("What are the limitations?", "It is 2-D, uses a coarse grid and normalized units, and has no dielectrics or extra conductors."),  # Q: limitations
]:  # end of the list
    with st.expander(question):  # a clickable box that opens
        st.write(answer)  # show the answer inside it

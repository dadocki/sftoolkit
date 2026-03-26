"""
SpaceForge v2.0 — Space Consultant Toolkit
============================================
Modules: Satellite Tracker | Orbital Propagation (multi-sat) | Launch Analytics
         Near-Earth Objects (risk gauges) | Mission Planner (Moon & Mars)
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import folium
from streamlit_folium import st_folium
from datetime import datetime, timedelta, timezone
import requests, math, io

# ──────────────────────────────────────────────
# PAGE CONFIG & CSS
# ──────────────────────────────────────────────
st.set_page_config(page_title="SpaceForge — Space Consultant Toolkit",
                   page_icon="🛰️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@400;600;700&family=Source+Sans+Pro:wght@300;400;600&display=swap');
.stApp{background:linear-gradient(180deg,#0a0e1a 0%,#101729 50%,#0d1320 100%)}
.sf-header{background:linear-gradient(135deg,#0d1b2a,#1b263b);border:1px solid rgba(0,180,255,.15);border-radius:12px;padding:1.5rem 2rem;margin-bottom:1.5rem;text-align:center}
.sf-header h1{font-family:'Chakra Petch',sans-serif;font-weight:700;font-size:2.4rem;background:linear-gradient(90deg,#00b4ff,#00e5a0);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0;letter-spacing:2px}
.sf-header p{color:#7b8da6;font-family:'Source Sans Pro',sans-serif;font-size:.95rem;margin:.3rem 0 0;letter-spacing:1px}
.sf-card{background:linear-gradient(145deg,#131b2e,#0f1724);border:1px solid rgba(0,180,255,.12);border-radius:10px;padding:1.2rem 1.5rem;margin-bottom:1rem;transition:border-color .3s}
.sf-card:hover{border-color:rgba(0,180,255,.35)}
.sf-card h3{font-family:'Chakra Petch',sans-serif;color:#00b4ff;font-size:1rem;margin:0 0 .4rem;text-transform:uppercase;letter-spacing:1px}
.sf-card .value{font-family:'Chakra Petch',sans-serif;color:#e0eaf5;font-size:2rem;font-weight:700}
.sf-card .label{color:#5a6d85;font-size:.8rem}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1121,#111b2e);border-right:1px solid rgba(0,180,255,.1)}
.module-title{font-family:'Chakra Petch',sans-serif;color:#00e5a0;font-size:1.6rem;font-weight:600;border-bottom:2px solid rgba(0,229,160,.2);padding-bottom:.5rem;margin-bottom:1rem}
.stPlotlyChart{border:1px solid rgba(0,180,255,.08);border-radius:10px;overflow:hidden}
.sf-about{background:linear-gradient(135deg,#0d1b2a,#162236);border:1px solid rgba(0,229,160,.15);border-radius:10px;padding:2rem;color:#a0b4cc;line-height:1.8}
.sf-ts{font-family:'Source Sans Pro',sans-serif;color:#5a6d85;font-size:.78rem;padding:2px 8px;background:rgba(0,180,255,.06);border-radius:4px;display:inline-block}
</style>""", unsafe_allow_html=True)

st.markdown("""<div class="sf-header"><h1>⬡ SPACEFORGE</h1>
<p>Space Consultant Toolkit — Satellites · Orbits · Launches · NEOs · Missions</p></div>""",
unsafe_allow_html=True)

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
PL = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,21,40,0.9)",
          font=dict(family="Source Sans Pro", color="#a0b4cc"),
          margin=dict(l=50,r=30,t=50,b=50), legend=dict(bgcolor="rgba(0,0,0,0)"))

ORBIT_COLORS = ["#00e5a0","#00b4ff","#ff6b6b","#ffc107","#c084fc"]

POPULAR_SATS = {"ISS (ZARYA)":25544,"HUBBLE":20580,"STARLINK-1007":44713,
    "NOAA 19":33591,"TERRA":25994,"GOES-16":41866,"JASON-3":41240,
    "SENTINEL-6A":46984,"LANDSAT 9":49260,"CRYOSAT-2":36508}

CITIES = {"New York":(40.7128,-74.006),"London":(51.5074,-0.1278),
    "Tokyo":(35.6762,139.6503),"Sydney":(-33.8688,151.2093),
    "Dubai":(25.2048,55.2708),"São Paulo":(-23.5505,-46.6333),
    "Cape Canaveral":(28.3922,-80.6077),"Baikonur":(45.62,63.305),
    "Kourou":(5.159,-52.6503),"Bangalore":(12.9716,77.5946)}

MU_E = 398600.4418; R_E = 6371.0; MU_SUN = 1.32712440018e11; AU = 1.496e8

TARGETS = {
    "Moon":{"dist":384400,"r":1737.4,"mu":4902.8,"color":"#c0c0c0"},
    "Mars":{"dist":225e6,"r":3389.5,"mu":42828.0,"color":"#c1440e","a_au":1.524}}

# Fallback TLEs — used when Celestrak is unreachable (cloud IPs often blocked).
# These are representative elements; positions drift over weeks but orbits stay valid.
FALLBACK_TLES = {
    25544: ("ISS (ZARYA)",
        "1 25544U 98067A   25070.50000000  .00016717  00000-0  10270-3 0  9993",
        "2 25544  51.6416 247.4627 0006703  69.9006 290.2320 15.49560000400001"),
    20580: ("HUBBLE",
        "1 20580U 90037B   25070.50000000  .00000764  00000-0  37862-4 0  9995",
        "2 20580  28.4699  44.2856 0002740 272.5400  87.4400 15.09429780500001"),
    44713: ("STARLINK-1007",
        "1 44713U 19074A   25070.50000000  .00001264  00000-0  93842-4 0  9997",
        "2 44713  53.0539 210.8820 0001450  83.0500 277.0600 15.06394290300001"),
    33591: ("NOAA 19",
        "1 33591U 09005A   25070.50000000  .00000048  00000-0  40267-4 0  9997",
        "2 33591  99.1928 114.3200 0013867 135.2000 225.0300 14.12515640800001"),
    25994: ("TERRA",
        "1 25994U 99068A   25070.50000000  .00000116  00000-0  32846-4 0  9995",
        "2 25994  98.1264 127.9000 0001234  95.0400 265.0800 14.57128560300001"),
}


def card(title, value, label=""):
    st.markdown(f'<div class="sf-card"><h3>{title}</h3><div class="value">{value}</div>'
                f'<div class="label">{label}</div></div>', unsafe_allow_html=True)


def csv_download(df, filename, label="📥 Export CSV"):
    """Render a CSV download button for any DataFrame."""
    st.download_button(label, df.to_csv(index=False).encode("utf-8"),
                       filename, "text/csv", use_container_width=True)


# ──────────────────────────────────────────────
# API CONFIG — reads from st.secrets with safe fallbacks
# ──────────────────────────────────────────────
def _secret(key, fallback=""):
    """Read from Streamlit secrets (cloud) or fall back to default."""
    try: return st.secrets[key]
    except Exception: return fallback

NASA_API_KEY = _secret("NASA_API_KEY", "DEMO_KEY")

# Shared session with proper headers — critical for cloud deployments
# Celestrak and others block the default python-requests User-Agent
_http = requests.Session()
_http.headers.update({
    "User-Agent": "SpaceForge/2.0 (Streamlit; space-consultant-toolkit)",
    "Accept": "application/json",
})

import time as _time

def _get_with_retry(url, params=None, timeout=25, retries=2, backoff=1.5):
    """GET with retry + exponential backoff — handles transient cloud failures."""
    last_err = None
    for attempt in range(retries + 1):
        try:
            r = _http.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                _time.sleep(backoff * (2 ** attempt))
                last_err = e; continue
            raise
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as e:
            last_err = e
            if attempt < retries:
                _time.sleep(backoff * (2 ** attempt)); continue
            raise
    raise last_err

# ──────────────────────────────────────────────
# DATA FETCHERS (cached — long TTL for cloud)
# The Space Devs free tier = 15 req/hr (shared IP on cloud),
# so we cache aggressively (4h) and fall back to demo data.
# ──────────────────────────────────────────────
@st.cache_data(ttl=7200, show_spinner=False)
def fetch_tle(norad_id: int) -> dict:
    """Fetch TLE from Celestrak, falling back to built-in data on failure."""
    # Try Celestrak first
    try:
        url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT=TLE"
        r = _get_with_retry(url, timeout=15, retries=1, backoff=1.0)
        lines = r.text.strip().splitlines()
        if len(lines) >= 3:
            return {"name":lines[0].strip(),"line1":lines[1].strip(),
                    "line2":lines[2].strip(),
                    "fetched":datetime.now(timezone.utc).isoformat(),
                    "source":"celestrak"}
    except Exception:
        pass  # fall through to built-in

    # Fallback to embedded TLEs (works offline / on blocked cloud IPs)
    if norad_id in FALLBACK_TLES:
        name, l1, l2 = FALLBACK_TLES[norad_id]
        return {"name":name,"line1":l1,"line2":l2,
                "fetched":"built-in (offline)","source":"fallback"}

    raise ValueError(f"Celestrak unreachable and no fallback TLE for NORAD {norad_id}")

@st.cache_data(ttl=14400, show_spinner=False)
def fetch_previous_launches(limit=100):
    r = _get_with_retry("https://ll.thespacedevs.com/2.2.0/launch/previous/",
                        params={"limit":limit,"ordering":"-net","mode":"list"}, timeout=25)
    return r.json().get("results",[])

@st.cache_data(ttl=14400, show_spinner=False)
def fetch_upcoming_launches(limit=20):
    r = _get_with_retry("https://ll.thespacedevs.com/2.2.0/launch/upcoming/",
                        params={"limit":limit,"ordering":"net","mode":"list"}, timeout=25)
    return r.json().get("results",[])

@st.cache_data(ttl=7200, show_spinner=False)
def fetch_neo(start, end):
    r = _get_with_retry("https://api.nasa.gov/neo/rest/v1/feed",
                        params={"start_date":start,"end_date":end,"api_key":NASA_API_KEY},
                        timeout=25)
    return r.json()


# ──────────────────────────────────────────────
# ORBITAL MATH
# ──────────────────────────────────────────────
def propagate_tle(l1, l2, name="SAT", minutes=120, step=60):
    from skyfield.api import load, EarthSatellite
    # builtin=True prevents Skyfield from downloading ~2MB from USNO on first run
    # — this download hangs indefinitely on Streamlit Cloud
    ts = load.timescale(builtin=True); sat = EarthSatellite(l1, l2, name, ts)
    now = datetime.now(timezone.utc); pts = []
    for i in range(0, minutes*60, step):
        t = ts.utc(now.year,now.month,now.day,now.hour,now.minute,now.second+i)
        sp = sat.at(t).subpoint()
        pts.append({"time_min":i/60,"lat":sp.latitude.degrees,
                     "lon":sp.longitude.degrees,"alt_km":sp.elevation.km,
                     "time_str":(now+timedelta(seconds=i)).strftime("%H:%M:%S")})
    return pts, sat, ts

def find_passes(sat, ts, lat, lon):
    from skyfield.api import wgs84
    loc = wgs84.latlon(lat, lon)
    now = ts.now(); end = ts.utc(now.utc_datetime()+timedelta(hours=48))
    try:
        times, evts = sat.find_events(loc, now, end, altitude_degrees=10.0)
        passes = []; i = 0
        while i < len(evts):
            if evts[i] == 0:
                rt = times[i].utc_datetime(); ct=rt; st_t=rt; mx=10
                if i+1<len(evts) and evts[i+1]==1:
                    ct=times[i+1].utc_datetime()
                    d=sat.at(times[i+1])-loc.at(times[i+1]); a,_,_=d.altaz(); mx=a.degrees
                if i+2<len(evts) and evts[i+2]==2: st_t=times[i+2].utc_datetime()
                passes.append({"Rise":rt.strftime("%Y-%m-%d %H:%M UTC"),
                    "Peak":ct.strftime("%H:%M UTC"),"Set":st_t.strftime("%H:%M UTC"),
                    "Max Elev":f"{mx:.1f}°",
                    "Duration":f"{(st_t-rt).total_seconds()/60:.1f} min"})
            i += 1
        return passes[:5]
    except Exception: return []

def hohmann_sun(r1, r2, mu=MU_SUN):
    at=(r1+r2)/2; v1c=math.sqrt(mu/r1); v2c=math.sqrt(mu/r2)
    vp=math.sqrt(mu*(2/r1-1/at)); va=math.sqrt(mu*(2/r2-1/at))
    return {"dv1":abs(vp-v1c),"dv2":abs(v2c-va),"dvt":abs(vp-v1c)+abs(v2c-va),
            "tof":math.pi*math.sqrt(at**3/mu)/86400,"at":at}

def lunar_transfer(leo=200, loi_alt=100):
    r1=R_E+leo; r2=384400.0; rlo=1737.4+loi_alt; at=(r1+r2)/2
    v_leo=math.sqrt(MU_E/r1); v_tli=math.sqrt(MU_E*(2/r1-1/at)); dv1=v_tli-v_leo
    va=math.sqrt(MU_E*(2/r2-1/at)); vm=math.sqrt(MU_E/r2); vinf=abs(va-vm)
    vh=math.sqrt(vinf**2+2*TARGETS["Moon"]["mu"]/rlo); vc=math.sqrt(TARGETS["Moon"]["mu"]/rlo)
    dv2=abs(vh-vc); tof=math.pi*math.sqrt(at**3/MU_E)/86400
    return {"dv1":dv1,"dv2":dv2,"dvt":dv1+dv2,"tof":tof,"leo":leo,"alt":loi_alt}

def mars_transfer(leo=200, moi_alt=250):
    sr=hohmann_sun(AU, 1.524*AU); rleo=R_E+leo
    vh=math.sqrt(sr["dv1"]**2+2*MU_E/rleo); vc=math.sqrt(MU_E/rleo); dv1=vh-vc
    rmo=TARGETS["Mars"]["r"]+moi_alt; mum=TARGETS["Mars"]["mu"]
    vhm=math.sqrt(sr["dv2"]**2+2*mum/rmo); vcm=math.sqrt(mum/rmo); dv2=abs(vhm-vcm)
    return {"dv1":dv1,"dv2":dv2,"dvt":dv1+dv2,"tof":sr["tof"],"leo":leo,"alt":moi_alt}

def kepl_to_pos(a, e, i_d, ra_d, w_d, steps=400):
    i,ra,w = math.radians(i_d),math.radians(ra_d),math.radians(w_d)
    pts=[]
    for k in range(steps):
        nu=math.radians(k*360/steps); r=a*(1-e**2)/(1+e*math.cos(nu))
        xp,yp=r*math.cos(nu),r*math.sin(nu)
        cr,sr,ca,sa,ci,si=math.cos(ra),math.sin(ra),math.cos(w),math.sin(w),math.cos(i),math.sin(i)
        x=(cr*ca-sr*sa*ci)*xp+(-cr*sa-sr*ca*ci)*yp
        y=(sr*ca+cr*sa*ci)*xp+(-sr*sa+cr*ca*ci)*yp
        z=(sa*si)*xp+(ca*si)*yp
        pts.append({"x":x,"y":y,"z":z,"r":r,"nu":math.degrees(nu)})
    return pts

def tle2kepl(l2):
    i=float(l2[8:16]); ra=float(l2[17:25]); e=float("0."+l2[26:33].strip())
    w=float(l2[34:42]); ma=float(l2[43:51]); mm=float(l2[52:63])
    n=mm*2*math.pi/86400; a=(MU_E/n**2)**(1/3)
    return {"a":a,"e":e,"i":i,"ra":ra,"w":w,"ma":ma,"mm":mm}

def parse_launch(lx):
    so=lx.get("status"); sn=so.get("name","?") if isinstance(so,dict) else str(so or "?")
    lsp=lx.get("launch_service_provider"); prov="Unknown"
    if isinstance(lsp,dict): prov=lsp.get("name","Unknown")
    rk="Unknown"; ro=lx.get("rocket")
    if isinstance(ro,dict):
        cfg=ro.get("configuration")
        if isinstance(cfg,dict): rk=cfg.get("name",cfg.get("full_name","Unknown"))
    if rk=="Unknown":
        nm=lx.get("name","")
        if " | " in nm: rk=nm.split(" | ")[0].strip()
    net=lx.get("net","") or ""
    yr=None
    if len(net)>=4:
        try: yr=int(net[:4])
        except: pass
    mi=lx.get("mission"); mn=mi.get("name","N/A") if isinstance(mi,dict) and mi else "N/A"
    return {"name":lx.get("name","?"),"date":net,"year":yr,"status":sn,
            "provider":prov,"rocket":rk,"mission":mn}


# ──────────────────────────────────────────────
# MODULE 0 — HOME
# ──────────────────────────────────────────────
def module_home():
    st.markdown('<div class="module-title">Mission Control — Dashboard</div>',unsafe_allow_html=True)
    st.markdown("Welcome to **SpaceForge**, your all-in-one space-sector analysis platform. "
                "Select a module from the sidebar to begin.")
    c1,c2,c3,c4=st.columns(4)
    with c1: card("Modules","5","Active tools")
    with c2: card("Satellites",str(len(POPULAR_SATS)),"Pre-loaded TLEs")
    with c3: card("Targets","2","Moon & Mars")
    with c4: card("APIs","3","Live data feeds")
    st.divider()
    q1,q2,q3=st.columns(3)
    with q1:
        st.info("🛰️ **Satellite Tracker** — Cached TLEs, refresh button, ground tracks, pass predictions")
        st.info("🚀 **Launch Analytics** — YoY growth, cumulative curves, market share, CSV export")
    with q2:
        st.info("🌍 **Orbital Propagation** — Compare up to 3 orbits side-by-side in 3D")
        st.info("☄️ **NEO Risk Visualizer** — Color-coded risk gauges, hazard scoring, exports")
    with q3:
        st.info("🪐 **Mission Planner** — Moon & Mars ΔV budgets, trajectory plots, sensitivity")
    st.divider()
    st.caption("Data: Celestrak (TLEs) · The Space Devs (launches) · NASA NeoWs (asteroids)")


# ──────────────────────────────────────────────
# MODULE 1 — SATELLITE TRACKER (cached + refresh)
# ──────────────────────────────────────────────
def module_satellite_tracker():
    st.markdown('<div class="module-title">🛰️ Real-Time Satellite Tracker</div>',unsafe_allow_html=True)

    c1,c2,c3=st.columns(3)
    with c1: sat_name=st.selectbox("Satellite",list(POPULAR_SATS.keys()),
                                    help="Select from pre-loaded NORAD catalog entries")
    with c2: prop_min=st.slider("Propagation window",30,360,120,30,
                                 help="How many minutes ahead to propagate the orbit")
    with c3: city=st.selectbox("Observer city",list(CITIES.keys()),
                                help="City for overhead pass predictions (elev > 10°)")

    # Track + Refresh buttons side by side
    bc1, bc2 = st.columns([3,1])
    with bc1: track=st.button("🔍 Track Satellite",use_container_width=True,type="primary")
    with bc2:
        refresh=st.button("🔄 Refresh TLE",use_container_width=True,
                          help="Clear cached TLE and re-fetch from Celestrak")

    if refresh:
        fetch_tle.clear()
        st.toast("TLE cache cleared — click Track to re-fetch.", icon="🔄")

    if track:
        nid = POPULAR_SATS[sat_name]
        with st.spinner(f"Fetching TLE for {sat_name}…"):
            try: tle=fetch_tle(nid)
            except Exception as ex: st.error(f"TLE fetch failed: {ex}"); return
        with st.spinner("Propagating orbit…"):
            try: pts,sobj,ts=propagate_tle(tle["line1"],tle["line2"],tle["name"],prop_min,30)
            except Exception as ex: st.error(f"Propagation error: {ex}"); return
        with st.spinner("Computing passes…"):
            cla,clo=CITIES[city]; passes=find_passes(sobj,ts,cla,clo)
        st.session_state["sat"]={
            "pts":pts,"tle":tle,"name":sat_name,"city":city,
            "coords":CITIES[city],"passes":passes,
            "ts":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")}

    if "sat" not in st.session_state:
        st.info("Select a satellite and click **Track Satellite** to begin."); return

    d=st.session_state["sat"]; df=pd.DataFrame(d["pts"]); cur=df.iloc[0]

    # Source indicator
    tle=d["tle"]
    if tle.get("source")=="fallback":
        st.warning("⚠️ Celestrak unreachable — using built-in TLE. Orbit shape is accurate "
                   "but ground track position may be offset. Click **Refresh TLE** to retry.",icon="📡")
        src_label="📡 Source: Built-in fallback TLE"
    else:
        src_label=f'📡 TLE from Celestrak: {tle.get("fetched","N/A")[:19]} UTC'
    st.markdown(f'<span class="sf-ts">{src_label} &nbsp;|&nbsp; Propagated: {d["ts"]}</span>',
                unsafe_allow_html=True)
    st.success(f'**{d["name"]}** — {cur["lat"]:.3f}° lat, {cur["lon"]:.3f}° lon, '
               f'{cur["alt_km"]:.1f} km alt')

    mc,cc=st.columns([3,2])
    with mc:
        m=folium.Map(location=[cur["lat"],cur["lon"]],zoom_start=3,tiles="CartoDB dark_matter")
        folium.PolyLine(list(zip(df["lat"],df["lon"])),color="#00e5a0",weight=2,
                        opacity=.8,dash_array="6").add_to(m)
        folium.CircleMarker([cur["lat"],cur["lon"]],radius=8,color="#00b4ff",
            fill=True,fill_color="#00b4ff",
            popup=f'{d["name"]}<br>Alt:{cur["alt_km"]:.0f}km').add_to(m)
        cla,clo=d["coords"]
        folium.Marker([cla,clo],popup=d["city"],
                      icon=folium.Icon(color="red",icon="home")).add_to(m)
        st_folium(m,height=420,use_container_width=True)
    with cc:
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=df["time_min"],y=df["alt_km"],mode="lines",
            line=dict(color="#00b4ff",width=2),fill="tozeroy",fillcolor="rgba(0,180,255,.1)"))
        fig.update_layout(title="Altitude Profile",xaxis_title="Time (min)",
                          yaxis_title="Altitude (km)",**PL,height=400)
        st.plotly_chart(fig,use_container_width=True)

    st.markdown(f"#### Next Passes over {d['city']}")
    if d["passes"]:
        pdf=pd.DataFrame(d["passes"])
        st.dataframe(pdf,use_container_width=True,hide_index=True)
        csv_download(pdf,f"passes_{d['name'].replace(' ','_')}.csv","📥 Export Passes CSV")
    else:
        st.info("No passes found in next 48 h (elev > 10°).")

    with st.expander("📄 Raw TLE"): st.code(f'{d["tle"]["name"]}\n{d["tle"]["line1"]}\n{d["tle"]["line2"]}')


# ──────────────────────────────────────────────
# MODULE 2 — MULTI-SATELLITE ORBITAL PROPAGATION
# ──────────────────────────────────────────────
def module_orbital_propagation():
    st.markdown('<div class="module-title">🌍 Multi-Satellite Orbital Comparison</div>',unsafe_allow_html=True)
    st.markdown("Add up to **3 satellites** via TLE or Keplerian elements and compare them side-by-side.")

    if "orbits" not in st.session_state: st.session_state["orbits"]=[]

    mode=st.radio("Input mode",["TLE","Keplerian Elements"],horizontal=True,
                  help="TLE: paste 3-line element set. Keplerian: enter orbital parameters manually.")

    if mode=="TLE":
        tle_text=st.text_area("Paste TLE (3 lines)",
            "ISS (ZARYA)\n1 25544U 98067A   24001.50000000  .00016717  00000-0  10270-3 0  9006\n"
            "2 25544  51.6400 208.1200 0007417  60.0000 300.1000 15.49560000999990",height=110,
            help="Format: Line 0 = name, Line 1 = TLE line 1, Line 2 = TLE line 2")
        if st.button("➕ Add Satellite",type="primary",use_container_width=True):
            lines=tle_text.strip().splitlines()
            if len(lines)<3: st.error("Need 3 lines."); return
            try: el=tle2kepl(lines[2].strip())
            except Exception as ex: st.error(f"Parse error: {ex}"); return
            if len(st.session_state["orbits"])>=3:
                st.warning("Max 3 orbits. Clear to add more."); return
            st.session_state["orbits"].append({"el":el,"name":lines[0].strip()})
            st.rerun()
    else:
        c1,c2,c3=st.columns(3)
        with c1:
            a=st.number_input("Semi-major axis (km)",6571.,50000.,6778.,10.,help="Distance from Earth center")
            e=st.number_input("Eccentricity",0.,0.99,0.0007,0.0001,format="%.4f",help="0 = circular, <1 = elliptical")
        with c2:
            inc=st.number_input("Inclination (°)",0.,180.,51.64,.1,help="Tilt vs equator")
            ra=st.number_input("RAAN (°)",0.,360.,208.,.1,help="Right ascension of ascending node")
        with c3:
            w=st.number_input("Arg. Perigee (°)",0.,360.,60.,.1,help="Angle from ascending node to periapsis")
            nm=st.text_input("Orbit label","Custom Orbit",help="Name for this orbit in the comparison")
        if st.button("➕ Add Orbit",type="primary",use_container_width=True):
            if len(st.session_state["orbits"])>=3:
                st.warning("Max 3 orbits."); return
            st.session_state["orbits"].append({"el":{"a":a,"e":e,"i":inc,"ra":ra,"w":w},"name":nm})
            st.rerun()

    # Manage orbits
    orbs=st.session_state["orbits"]
    if not orbs: st.info("Add at least one satellite to visualize."); return

    # Show chips + clear
    chip_cols=st.columns(len(orbs)+1)
    for idx,o in enumerate(orbs):
        with chip_cols[idx]:
            clr=ORBIT_COLORS[idx%len(ORBIT_COLORS)]
            st.markdown(f'<span style="color:{clr};font-weight:600">⬤ {o["name"]}</span>',
                        unsafe_allow_html=True)
    with chip_cols[-1]:
        if st.button("🗑️ Clear All",use_container_width=True):
            st.session_state["orbits"]=[]; st.rerun()

    # Build comparison table
    comp_rows=[]
    all_positions=[]
    for idx,o in enumerate(orbs):
        el=o["el"]; a=el["a"]; e=el["e"]; i_d=el["i"]; ra_d=el["ra"]; w_d=el["w"]
        pts=kepl_to_pos(a,e,i_d,ra_d,w_d)
        all_positions.append({"name":o["name"],"pts":pts,"el":el,"color":ORBIT_COLORS[idx%len(ORBIT_COLORS)]})
        per=a*(1-e)-R_E; apo=a*(1+e)-R_E
        period=2*math.pi*math.sqrt(a**3/MU_E)/60
        comp_rows.append({"Satellite":o["name"],"Perigee (km)":f"{per:.1f}",
            "Apogee (km)":f"{apo:.1f}","Period (min)":f"{period:.1f}",
            "Incl (°)":f"{i_d:.2f}","Ecc":f"{e:.4f}","SMA (km)":f"{a:.1f}"})

    # Stats
    st.dataframe(pd.DataFrame(comp_rows),use_container_width=True,hide_index=True)
    csv_download(pd.DataFrame(comp_rows),"orbit_comparison.csv","📥 Export Comparison CSV")

    tab3d,tab2d,tab_alt=st.tabs(["3D Orbits","Ground Tracks","Altitude Profiles"])

    with tab3d:
        u=np.linspace(0,2*np.pi,50); v=np.linspace(0,np.pi,30)
        xe=R_E*np.outer(np.cos(u),np.sin(v))
        ye=R_E*np.outer(np.sin(u),np.sin(v))
        ze=R_E*np.outer(np.ones_like(u),np.cos(v))
        fig=go.Figure()
        fig.add_trace(go.Surface(x=xe,y=ye,z=ze,colorscale=[[0,"#1a3a5c"],[1,"#2a6496"]],
                                  showscale=False,opacity=.5))
        for op in all_positions:
            df=pd.DataFrame(op["pts"])
            fig.add_trace(go.Scatter3d(x=df["x"],y=df["y"],z=df["z"],mode="lines",
                line=dict(color=op["color"],width=3),name=op["name"]))
        fig.update_layout(title="3D Orbit Comparison",
            scene=dict(xaxis=dict(showgrid=False,showticklabels=False,title=""),
                       yaxis=dict(showgrid=False,showticklabels=False,title=""),
                       zaxis=dict(showgrid=False,showticklabels=False,title=""),
                       bgcolor="rgba(10,14,26,1)",aspectmode="data"),**PL,height=550)
        st.plotly_chart(fig,use_container_width=True)

    with tab2d:
        fig=go.Figure()
        for op in all_positions:
            el=op["el"]; per=2*math.pi*math.sqrt(el["a"]**3/MU_E)/60
            df=pd.DataFrame(op["pts"]); lats,lons=[],[]
            rot=360/len(df)*(per/1440)
            for j,row in df.iterrows():
                rt=math.sqrt(row["x"]**2+row["y"]**2+row["z"]**2)
                lats.append(math.degrees(math.asin(row["z"]/rt)))
                lon=math.degrees(math.atan2(row["y"],row["x"]))-j*rot
                lons.append(((lon+180)%360)-180)
            fig.add_trace(go.Scattergeo(lat=lats,lon=lons,mode="lines",
                line=dict(color=op["color"],width=2),name=op["name"]))
        fig.update_geos(showcountries=True,countrycolor="#2a3a50",showcoastlines=True,
            coastlinecolor="#2a4a60",showland=True,landcolor="#0d1b2a",showocean=True,
            oceancolor="#060d17",showlakes=False,bgcolor="rgba(0,0,0,0)",
            projection_type="natural earth")
        fig.update_layout(title="Ground Track Comparison",**PL,height=450)
        st.plotly_chart(fig,use_container_width=True)

    with tab_alt:
        fig=go.Figure()
        for op in all_positions:
            df=pd.DataFrame(op["pts"])
            fig.add_trace(go.Scatter(x=df["nu"],y=[r-R_E for r in df["r"]],mode="lines",
                line=dict(color=op["color"],width=2),name=op["name"]))
        fig.update_layout(title="Altitude vs True Anomaly",xaxis_title="True Anomaly (°)",
                          yaxis_title="Altitude (km)",**PL)
        st.plotly_chart(fig,use_container_width=True)


# ──────────────────────────────────────────────
# MODULE 3 — LAUNCH ANALYTICS (consultant-grade)
# ──────────────────────────────────────────────
def module_launch_analytics():
    st.markdown('<div class="module-title">🚀 Space Launch Analytics Dashboard</div>',unsafe_allow_html=True)

    past,upcoming=[],[]
    with st.spinner("Fetching launch data…"):
        try: past=fetch_previous_launches(100)
        except: pass
        try: upcoming=fetch_upcoming_launches(20)
        except: pass
    raw=past+upcoming
    using_demo=False
    if not raw:
        using_demo=True
        raw=_demo_launches()
    if using_demo:
        st.warning("⚠️ The Space Devs API is rate-limited (15 req/hr on free tier, shared IP on cloud). "
                   "Showing built-in demo dataset. Data will auto-cache for 4 hours once a live fetch succeeds.",
                   icon="📡")

    records=[parse_launch(lx) for lx in raw]
    df=pd.DataFrame(records).dropna(subset=["year"]); df["year"]=df["year"].astype(int)
    if df.empty: st.warning("No records parsed."); return

    # Filters with tooltips
    f1,f2,f3=st.columns(3)
    with f1:
        yrs=sorted(df["year"].unique())
        sel_y=st.multiselect("Year",yrs,default=yrs,help="Filter by launch year")
    with f2:
        provs=sorted(df["provider"].unique())
        sel_p=st.multiselect("Provider",provs,default=provs,help="Filter by launch service provider")
    with f3:
        stats=sorted(df["status"].unique())
        sel_s=st.multiselect("Status",stats,default=stats,help="Filter by mission outcome")

    df_f=df[df["year"].isin(sel_y)&df["provider"].isin(sel_p)&df["status"].isin(sel_s)]
    if df_f.empty: st.warning("No matches."); return

    # KPIs
    k1,k2,k3,k4=st.columns(4)
    ns=len(df_f[df_f["status"].str.contains("Success",case=False,na=False)])
    with k1: card("Launches",str(len(df_f)),"Filtered")
    with k2: card("Success Rate",f"{100*ns/len(df_f):.1f}%" if len(df_f) else "—","")
    with k3: card("Providers",str(df_f["provider"].nunique()),"Unique")
    with k4: card("Rockets",str(df_f["rocket"].nunique()),"Unique configs")

    # Row 1: Year + Provider Market Share
    ch1,ch2=st.columns(2)
    with ch1:
        by_yr=df_f.groupby("year").size().reset_index(name="count")
        fig=go.Figure()
        fig.add_trace(go.Bar(x=by_yr["year"],y=by_yr["count"],marker_color="#00b4ff",name="Launches"))
        # Cumulative overlay
        by_yr["cum"]=by_yr["count"].cumsum()
        fig.add_trace(go.Scatter(x=by_yr["year"],y=by_yr["cum"],mode="lines+markers",
            line=dict(color="#00e5a0",width=2),marker=dict(size=6),name="Cumulative",yaxis="y2"))
        fig.update_layout(title="Launches by Year (+ Cumulative)",
            yaxis=dict(title="Count"),yaxis2=dict(title="Cumulative",overlaying="y",side="right",
            showgrid=False,color="#00e5a0"),xaxis=dict(dtick=1),**PL)
        st.plotly_chart(fig,use_container_width=True)
    with ch2:
        bp=df_f["provider"].value_counts().head(8).reset_index()
        bp.columns=["provider","count"]
        fig=px.pie(bp,names="provider",values="count",title="Provider Market Share (Top 8)",
                   color_discrete_sequence=px.colors.sequential.Tealgrn,hole=.35)
        fig.update_layout(**PL); st.plotly_chart(fig,use_container_width=True)

    # Row 2: YoY Provider stacked + Status
    ch3,ch4=st.columns(2)
    with ch3:
        # Provider-by-year stacked bar (top 5)
        top5=df_f["provider"].value_counts().head(5).index.tolist()
        dfp=df_f[df_f["provider"].isin(top5)]
        ct=dfp.groupby(["year","provider"]).size().reset_index(name="count")
        fig=px.bar(ct,x="year",y="count",color="provider",title="Top 5 Providers — Year-over-Year",
                   barmode="stack",color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(**PL,xaxis=dict(dtick=1)); st.plotly_chart(fig,use_container_width=True)
    with ch4:
        sc=df_f["status"].value_counts().reset_index(); sc.columns=["status","count"]
        cmap={"Launch Successful":"#00e5a0","Success":"#00e5a0","Launch Failure":"#ff4d6a",
              "Failure":"#ff4d6a","Partial Failure":"#ff8c42","Go for Launch":"#ffc107",
              "TBD":"#888","To Be Determined":"#888","TBC":"#888"}
        fig=px.bar(sc,x="status",y="count",color="status",title="Outcome Breakdown",
                   color_discrete_map=cmap)
        fig.update_layout(**PL); st.plotly_chart(fig,use_container_width=True)

    # Timeline
    dft=df_f.copy(); dft["dp"]=pd.to_datetime(dft["date"],errors="coerce")
    dft=dft.dropna(subset=["dp"]).sort_values("dp")
    if len(dft)>0:
        fig=px.scatter(dft,x="dp",y="provider",color="status",hover_name="name",
            title="Launch Timeline",color_discrete_sequence=px.colors.qualitative.Set2,
            labels={"dp":"Date","provider":"Provider"})
        fig.update_layout(**PL,height=380); st.plotly_chart(fig,use_container_width=True)

    with st.expander("📋 Full Launch Data"):
        st.dataframe(df_f,use_container_width=True,hide_index=True)
        csv_download(df_f,"spaceforge_launches.csv")

def _demo_launches():
    """Realistic demo dataset: ~150 launches spanning 2020-2026 with proportional providers."""
    import random; random.seed(2026)
    providers=[("SpaceX","Falcon 9",55),("SpaceX","Falcon Heavy",3),("ULA","Atlas V",5),
        ("ULA","Vulcan Centaur",3),("Arianespace","Ariane 5",4),("Arianespace","Ariane 6",3),
        ("Roscosmos","Soyuz-2",8),("ISRO","PSLV",4),("ISRO","GSLV Mk III",2),
        ("CASC","Long March 5",6),("CASC","Long March 2D",5),
        ("Rocket Lab","Electron",8),("Mitsubishi Heavy Industries","H-IIA",2),
        ("Blue Origin","New Glenn",2)]
    pool=[(p,r) for p,r,w in providers for _ in range(w)]
    missions=["Starlink Group","GPS III","OneWeb","Turksat","SES","Intelsat",
              "NROL","CRS","Crew Dragon","Chandrayaan","Tianwen","ALOS","GOES",
              "CST-100 Starliner","Europa Clipper","Artemis","Transporter"]
    recs=[]
    for yr in range(2020,2027):
        n=random.randint(18,28) if yr<2026 else random.randint(8,14)
        for j in range(n):
            p,r=random.choice(pool)
            mo=random.randint(1,12); dy=random.randint(1,28)
            # ~94% success, ~4% failure, ~2% partial
            roll=random.random()
            s="Launch Successful" if roll<.94 else ("Launch Failure" if roll<.98 else "Partial Failure")
            if yr==2026 and j>n-4: s="Go for Launch"  # upcoming
            mi=f"{random.choice(missions)}-{random.randint(1,99)}"
            recs.append({"name":f"{r} | {mi}","net":f"{yr}-{mo:02d}-{dy:02d}T{random.randint(0,23):02d}:00:00Z",
                "status":{"name":s},"launch_service_provider":{"name":p},
                "rocket":{"configuration":{"name":r}},"mission":{"name":mi}})
    return recs


# ──────────────────────────────────────────────
# MODULE 4 — NEO RISK VISUALIZER (with gauges)
# ──────────────────────────────────────────────
def module_neo_visualizer():
    st.markdown('<div class="module-title">☄️ Near-Earth Object Risk Visualizer</div>',unsafe_allow_html=True)

    c1,c2=st.columns(2)
    with c1: start=st.date_input("Start",datetime.now().date(),help="NeoWs query start (max 7 days)")
    with c2: end=st.date_input("End",datetime.now().date()+timedelta(days=6),help="NeoWs query end")
    if (end-start).days>7: st.warning("Clamped to 7 days."); end=start+timedelta(days=7)

    if st.button("🔭 Fetch NEO Data",type="primary",use_container_width=True):
        with st.spinner("Querying NASA NeoWs…"):
            try: data=fetch_neo(start.isoformat(),end.isoformat())
            except: data=_demo_neo()
        st.session_state["neo"]=data

    if "neo" not in st.session_state:
        st.info("Select a date range and click **Fetch NEO Data**."); return

    neos=[]
    for ds,objs in st.session_state["neo"].get("near_earth_objects",{}).items():
        for obj in objs:
            for ca in obj.get("close_approach_data",[]):
                mk=float(ca.get("miss_distance",{}).get("kilometers",0))
                vel=float(ca.get("relative_velocity",{}).get("kilometers_per_second",0))
                dmin=obj.get("estimated_diameter",{}).get("meters",{}).get("estimated_diameter_min",0)
                dmax=obj.get("estimated_diameter",{}).get("meters",{}).get("estimated_diameter_max",0)
                haz=obj.get("is_potentially_hazardous_asteroid",False)
                risk=(1/(mk/1e6))*vel*((dmin+dmax)/2)/100 if mk>0 else 0
                if haz: risk*=2
                neos.append({"name":obj.get("name","?"),"date":ca.get("close_approach_date",ds),
                    "miss_km":mk,"miss_LD":float(ca.get("miss_distance",{}).get("lunar",0)),
                    "vel":vel,"d_min":dmin,"d_max":dmax,"hazardous":haz,"risk":round(risk,2)})
    if not neos: st.info("No NEOs found."); return
    df=pd.DataFrame(neos).sort_values("risk",ascending=False)

    # KPIs
    n1,n2,n3,n4=st.columns(4)
    with n1: card("NEOs",str(len(df)),"Close approaches")
    with n2: card("Hazardous",str(int(df["hazardous"].sum())),"PHA flagged")
    with n3: card("Closest",f'{df["miss_LD"].min():.2f} LD',"Lunar distances")
    with n4: card("Fastest",f'{df["vel"].max():.1f} km/s',"Relative velocity")

    # ── Risk Gauges for top 3 ──
    st.markdown("#### Threat Level — Top 3 Close Approaches")
    top3=df.head(3)
    gcols=st.columns(min(3,len(top3)))
    max_risk=df["risk"].max() if df["risk"].max()>0 else 1
    for idx,row in enumerate(top3.itertuples()):
        with gcols[idx]:
            norm=min(row.risk/max_risk,1.0)
            color="#00e5a0" if norm<.33 else ("#ffc107" if norm<.66 else "#ff4d6a")
            level="LOW" if norm<.33 else ("MEDIUM" if norm<.66 else "HIGH")
            fig=go.Figure(go.Indicator(
                mode="gauge+number",value=row.risk,
                title={"text":f"{row.name}","font":{"size":13,"color":"#a0b4cc"}},
                number={"font":{"size":28,"color":color}},
                gauge={"axis":{"range":[0,max_risk*1.1],"tickcolor":"#3a4a60"},
                       "bar":{"color":color},
                       "bgcolor":"#0d1320",
                       "bordercolor":"#1a2a40",
                       "steps":[{"range":[0,max_risk*.33],"color":"rgba(0,229,160,.12)"},
                                {"range":[max_risk*.33,max_risk*.66],"color":"rgba(255,193,7,.12)"},
                                {"range":[max_risk*.66,max_risk*1.1],"color":"rgba(255,77,106,.12)"}],
                       "threshold":{"line":{"color":"white","width":2},"value":row.risk}}))
            fig.update_layout(height=200,margin=dict(l=20,r=20,t=40,b=10),
                              paper_bgcolor="rgba(0,0,0,0)",font=dict(color="#a0b4cc"))
            st.plotly_chart(fig,use_container_width=True)
            st.markdown(f'<div style="text-align:center;font-weight:700;color:{color}">{level}</div>',
                        unsafe_allow_html=True)

    # Charts
    ch1,ch2=st.columns(2)
    with ch1:
        fig=px.scatter(df,x="miss_LD",y="vel",size="d_max",color="hazardous",hover_name="name",
            title="Distance vs Velocity",color_discrete_map={True:"#ff4d6a",False:"#00b4ff"},
            labels={"miss_LD":"Miss Distance (LD)","vel":"Velocity (km/s)"})
        fig.update_layout(**PL); st.plotly_chart(fig,use_container_width=True)
    with ch2:
        fig=px.bar(df.head(10),x="name",y="risk",color="risk",color_continuous_scale="YlOrRd",
                   title="Top 10 Risk Scores")
        fig.update_layout(**PL,xaxis_tickangle=-45); st.plotly_chart(fig,use_container_width=True)

    fig=px.histogram(df,x="d_max",nbins=20,title="Size Distribution (est. max diameter m)",
                     color_discrete_sequence=["#00e5a0"])
    fig.update_layout(**PL); st.plotly_chart(fig,use_container_width=True)

    st.markdown("#### Sortable NEO Table")
    max_r=df["risk"].max() if df["risk"].max()>0 else 1
    st.dataframe(df,use_container_width=True,hide_index=True,
        column_config={"risk":st.column_config.ProgressColumn(
            "Risk Score",format="%.2f",min_value=0,max_value=float(max_r*1.1))})
    csv_download(df,"spaceforge_neo_data.csv")

def _demo_neo():
    import random; random.seed(42)
    objs={}
    for d in range(7):
        ds=(datetime.now().date()+timedelta(days=d)).isoformat()
        objs[ds]=[{"name":f"(2024 {'ABCDEFGHIJKLM'[random.randint(0,12)]}{random.randint(1,99)})",
            "is_potentially_hazardous_asteroid":random.random()>.75,
            "estimated_diameter":{"meters":{"estimated_diameter_min":random.uniform(5,200),
                "estimated_diameter_max":random.uniform(50,500)}},
            "close_approach_data":[{"close_approach_date":ds,
                "miss_distance":{"kilometers":str(random.uniform(5e5,5e7)),
                    "lunar":str(random.uniform(1,50))},
                "relative_velocity":{"kilometers_per_second":str(random.uniform(3,30))}}]
        } for _ in range(random.randint(3,8))]
    return {"near_earth_objects":objs}


# ──────────────────────────────────────────────
# MODULE 5 — MISSION PLANNER (Moon & Mars)
# ──────────────────────────────────────────────
def module_mission_planner():
    st.markdown('<div class="module-title">🪐 Mission Planner — Moon & Mars</div>',unsafe_allow_html=True)
    st.markdown("Compute **Hohmann transfer** ΔV and flight time from LEO.")

    dest=st.radio("Destination",["Moon","Mars"],horizontal=True,
                  help="Moon: Earth-centered transfer. Mars: heliocentric Hohmann.")
    c1,c2=st.columns(2)
    with c1: leo=st.number_input("LEO altitude (km)",160,2000,200,10,help="Parking orbit above Earth surface")
    with c2:
        ta=st.number_input("Target orbit alt (km)",20 if dest=="Moon" else 100,
                           500 if dest=="Moon" else 1000,100 if dest=="Moon" else 250,10,
                           help="Orbit altitude at destination body")

    if st.button("🧮 Compute Transfer",type="primary",use_container_width=True):
        r=lunar_transfer(leo,ta) if dest=="Moon" else mars_transfer(leo,ta)
        st.session_state["msn"]={"dest":dest,"r":r,"leo":leo,"ta":ta}

    if "msn" not in st.session_state:
        st.info("Configure mission and click **Compute Transfer**."); return

    m=st.session_state["msn"]; r=m["r"]; d=m["dest"]
    rc1,rc2,rc3,rc4=st.columns(4)
    b1l="TLI" if d=="Moon" else "TMI"; b2l="LOI" if d=="Moon" else "MOI"
    with rc1: card(f"{b1l} Burn",f'{r["dv1"]:.3f} km/s',"Departure burn")
    with rc2: card(f"{b2l} Burn",f'{r["dv2"]:.3f} km/s',"Arrival burn")
    with rc3: card("Total ΔV",f'{r["dvt"]:.3f} km/s',"Mission budget")
    with rc4:
        if d=="Moon": card("Flight Time",f'{r["tof"]:.2f} d',f'≈ {r["tof"]*24:.1f} h')
        else: card("Flight Time",f'{r["tof"]:.1f} d',f'≈ {r["tof"]/30.44:.1f} mo')

    if d=="Moon": _draw_lunar(r)
    else: _draw_mars(r)

    # Sensitivity
    st.markdown("#### ΔV Sensitivity — LEO Altitude")
    ar=np.arange(160,2001,20)
    dvs=[(lunar_transfer(a,m["ta"]) if d=="Moon" else mars_transfer(a,m["ta"]))["dvt"] for a in ar]
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=ar,y=dvs,mode="lines",line=dict(color="#00e5a0",width=2),
        fill="tozeroy",fillcolor="rgba(0,229,160,.08)"))
    fig.add_vline(x=m["leo"],line_dash="dash",line_color="#ff4d6a",
                  annotation_text=f'Selected: {m["leo"]} km')
    fig.update_layout(title=f"Total ΔV vs LEO → {d}",xaxis_title="LEO Alt (km)",
                      yaxis_title="ΔV (km/s)",**PL)
    st.plotly_chart(fig,use_container_width=True)

    # Comparison table
    st.markdown("#### Moon vs Mars Comparison")
    ml=lunar_transfer(m["leo"],100); ma=mars_transfer(m["leo"],250)
    comp=pd.DataFrame([
        {"Dest":"Moon (100 km LLO)","Burn 1":f"{ml['dv1']:.3f}","Burn 2":f"{ml['dv2']:.3f}",
         "Total ΔV":f"{ml['dvt']:.3f}","Flight":f"{ml['tof']:.2f} d"},
        {"Dest":"Mars (250 km LMO)","Burn 1":f"{ma['dv1']:.3f}","Burn 2":f"{ma['dv2']:.3f}",
         "Total ΔV":f"{ma['dvt']:.3f}","Flight":f"{ma['tof']:.1f} d"}])
    st.dataframe(comp,use_container_width=True,hide_index=True)
    csv_download(comp,"mission_comparison.csv")


def _draw_lunar(r):
    fig=go.Figure(); th=np.linspace(0,2*np.pi,100)
    fig.add_trace(go.Scatter(x=6.371*np.cos(th),y=6.371*np.sin(th),mode="lines",
        line=dict(color="#4a90d9",width=2),fill="toself",fillcolor="rgba(74,144,217,.2)",name="Earth"))
    rl=(R_E+r["leo"])/1000
    fig.add_trace(go.Scatter(x=rl*np.cos(th),y=rl*np.sin(th),mode="lines",
        line=dict(color="#00b4ff",width=1,dash="dot"),name="LEO"))
    r1=R_E+r["leo"]; r2=384400.; at=(r1+r2)/2; et=(r2-r1)/(r2+r1)
    tt=np.linspace(0,np.pi,200); rt=at*(1-et**2)/(1+et*np.cos(tt))
    fig.add_trace(go.Scatter(x=rt*np.cos(tt)/1000,y=rt*np.sin(tt)/1000,mode="lines",
        line=dict(color="#00e5a0",width=3),name="Transfer"))
    fig.add_trace(go.Scatter(x=384.4+1.737*np.cos(th),y=1.737*np.sin(th),mode="lines",
        line=dict(color="#c0c0c0",width=2),fill="toself",fillcolor="rgba(192,192,192,.3)",name="Moon"))
    fig.update_layout(title="Earth → Moon",xaxis=dict(title="×1000 km",scaleanchor="y"),
                      yaxis=dict(title="×1000 km"),**PL,height=480)
    st.plotly_chart(fig,use_container_width=True)

def _draw_mars(r):
    fig=go.Figure(); th=np.linspace(0,2*np.pi,200)
    fig.add_trace(go.Scatter(x=np.cos(th),y=np.sin(th),mode="lines",
        line=dict(color="#4a90d9",width=1.5,dash="dot"),name="Earth Orbit",opacity=.5))
    fig.add_trace(go.Scatter(x=1.524*np.cos(th),y=1.524*np.sin(th),mode="lines",
        line=dict(color="#c1440e",width=1.5,dash="dot"),name="Mars Orbit",opacity=.5))
    at=(1+1.524)/2; et=(1.524-1)/(1.524+1); tt=np.linspace(0,np.pi,100)
    rt=at*(1-et**2)/(1+et*np.cos(tt))
    fig.add_trace(go.Scatter(x=rt*np.cos(tt),y=rt*np.sin(tt),mode="lines",
        line=dict(color="#00e5a0",width=3),name="Hohmann"))
    fig.add_trace(go.Scatter(x=[1],y=[0],mode="markers+text",marker=dict(color="#4a90d9",size=12),
        text=["Earth"],textposition="top center",textfont=dict(color="#4a90d9"),showlegend=False))
    fig.add_trace(go.Scatter(x=[-1.524],y=[0],mode="markers+text",marker=dict(color="#c1440e",size=10),
        text=["Mars"],textposition="top center",textfont=dict(color="#c1440e"),showlegend=False))
    fig.add_trace(go.Scatter(x=[0],y=[0],mode="markers",
        marker=dict(color="#FFD700",size=16,symbol="star"),showlegend=False))
    fig.update_layout(title="Earth → Mars Hohmann",xaxis=dict(title="AU",range=[-2,2],scaleanchor="y"),
                      yaxis=dict(title="AU",range=[-2,2]),**PL,height=530)
    st.plotly_chart(fig,use_container_width=True)


# ──────────────────────────────────────────────
# ABOUT
# ──────────────────────────────────────────────
def module_about():
    st.markdown('<div class="module-title">About SpaceForge</div>',unsafe_allow_html=True)
    st.markdown("""<div class="sf-about">
    <h3 style="color:#00e5a0;font-family:'Chakra Petch',sans-serif;margin-top:0">⬡ SpaceForge v2.0</h3>
    <p>Built by a <strong style="color:#e0eaf5">space-sector consultant</strong> for analysts,
    engineers, and strategists in commercial space.</p>
    <p><strong style="color:#00b4ff">v2.0 highlights:</strong></p>
    <ul style="color:#a0b4cc">
        <li><strong style="color:#00b4ff">Satellite Tracker</strong> — Cached TLEs with refresh button, timestamp display, CSV export</li>
        <li><strong style="color:#00b4ff">Orbital Propagation</strong> — Compare up to 3 orbits side-by-side in 3D</li>
        <li><strong style="color:#00b4ff">Launch Analytics</strong> — Cumulative curves, YoY stacked bars, donut charts, CSV export</li>
        <li><strong style="color:#00b4ff">NEO Risk</strong> — Color-coded gauge indicators, improved scoring, CSV export</li>
        <li><strong style="color:#00b4ff">Mission Planner</strong> — Moon & Mars with sensitivity analysis and comparison tables</li>
    </ul>
    <p style="margin-top:1rem;color:#5a6d85;font-size:.85rem">
    v2.0 MVP · Streamlit + Plotly + Folium + Skyfield<br>
    Data: Celestrak · The Space Devs · NASA NeoWs<br>
    © 2026 SpaceForge Consulting. For demonstration and analytical purposes.</p>
    </div>""",unsafe_allow_html=True)


# ──────────────────────────────────────────────
# SIDEBAR NAV
# ──────────────────────────────────────────────
st.sidebar.markdown("""<div style="text-align:center;padding:.8rem 0 1.2rem">
<span style="font-family:'Chakra Petch',sans-serif;font-size:1.4rem;font-weight:700;
background:linear-gradient(90deg,#00b4ff,#00e5a0);-webkit-background-clip:text;
-webkit-text-fill-color:transparent">⬡ SPACEFORGE</span></div>""",unsafe_allow_html=True)

NAV={"🏠 Home":module_home,"🛰️ Satellite Tracker":module_satellite_tracker,
     "🌍 Orbital Propagation":module_orbital_propagation,"🚀 Launch Analytics":module_launch_analytics,
     "☄️ NEO Risk Visualizer":module_neo_visualizer,"🪐 Mission Planner":module_mission_planner,
     "ℹ️ About":module_about}
sel=st.sidebar.selectbox("Navigation",list(NAV.keys()),label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("SpaceForge v2.0 · © 2026")
st.sidebar.caption("Data refreshed hourly (cached)")
NAV[sel]()

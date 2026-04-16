import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json, time

st.set_page_config(
    page_title="BlogRec",
    page_icon="📖",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.block-container { padding-top: 2.5rem; max-width: 820px; }
h1,h2,h3 { font-family: 'DM Serif Display', serif; font-weight: 400 !important; }

.brand { font-family:'DM Serif Display',serif; font-size:28px; color:#1a1a1a; letter-spacing:-0.5px; }
.brand span { color:#4F8EF7; }

.step-pill { display:inline-flex; align-items:center; gap:6px; background:#F0F4FF;
    color:#4F8EF7; border-radius:20px; padding:4px 14px; font-size:12px; font-weight:600;
    letter-spacing:.5px; text-transform:uppercase; margin-bottom:12px; }

.card { background:#fff; border:1px solid #E8EDF5; border-radius:16px;
    padding:24px 28px; margin-bottom:16px; transition:box-shadow .2s; }
.card:hover { box-shadow: 0 4px 20px rgba(79,142,247,.1); border-color:#C5D5F8; }

.blog-card { background:#FAFBFF; border:1px solid #E8EDF5; border-radius:14px;
    padding:18px 22px; margin-bottom:12px; }
.blog-title { font-size:15px; font-weight:600; color:#1a1a1a; margin-bottom:6px; }
.blog-meta  { font-size:12px; color:#888; margin-bottom:10px; }

.rec-card { background:#fff; border:1.5px solid #E8EDF5; border-radius:14px;
    padding:18px 22px; margin-bottom:12px; border-left:4px solid #4F8EF7; }
.rec-rank { font-size:11px; font-weight:700; color:#4F8EF7; text-transform:uppercase;
    letter-spacing:.8px; margin-bottom:4px; }
.rec-title { font-size:16px; font-weight:600; color:#1a1a1a; margin-bottom:6px; }
.rec-meta  { font-size:13px; color:#666; }

.badge { display:inline-block; padding:3px 11px; border-radius:20px;
    font-size:11px; font-weight:600; margin-right:5px; }

.match-wrap { background:#EEF2FF; border-radius:6px; height:7px; flex:1; overflow:hidden; }
.match-fill { height:7px; border-radius:6px; background:linear-gradient(90deg,#4F8EF7,#7BB3FA); }

.nav-btn { display:inline-flex; align-items:center; gap:6px; background:#4F8EF7;
    color:#fff !important; border-radius:10px; padding:10px 22px; font-size:14px;
    font-weight:600; text-decoration:none; cursor:pointer; border:none; }

.info-box { background:#F0F4FF; border-radius:12px; padding:14px 18px;
    font-size:14px; color:#1a1a1a; margin:12px 0; border-left:3px solid #4F8EF7; }

.stat-box { background:#FAFBFF; border:1px solid #E8EDF5; border-radius:12px;
    padding:16px 20px; text-align:center; }
.stat-num  { font-family:'DM Serif Display',serif; font-size:32px; color:#4F8EF7; }
.stat-label{ font-size:12px; color:#888; text-transform:uppercase; letter-spacing:.5px; }

.user-row { display:flex; align-items:center; gap:14px; background:#FAFBFF;
    border:1px solid #E8EDF5; border-radius:12px; padding:14px 18px; margin-bottom:10px; }
.avatar { width:40px; height:40px; border-radius:50%; background:#4F8EF7;
    display:flex; align-items:center; justify-content:center;
    font-weight:700; font-size:15px; color:#fff; flex-shrink:0; }
.divider { border:none; border-top:1px solid #EEF0F5; margin:1.5rem 0; }

.like-btn { font-size:22px; cursor:pointer; }
.liked { color:#E8526A; }
.neutral { color:#ccc; }

.onboard-header { text-align:center; padding:2rem 0 1rem; }
.progress-bar { background:#EEF2FF; border-radius:10px; height:6px; margin:8px 0 24px; }
.progress-fill { background:#4F8EF7; height:6px; border-radius:10px; transition:width .4s; }
</style>
""", unsafe_allow_html=True)

# ── Seed blog data ──────────────────────────────────────────────────
BLOGS = [
    {"id":1,  "title":"Getting Started with Python",        "category":"Programming", "tags":"python beginner tutorial basics syntax",             "author":"Alice",  "reads":4200},
    {"id":2,  "title":"Deep Learning Explained Simply",     "category":"AI/ML",       "tags":"deep learning neural network AI beginner",           "author":"Bob",    "reads":6800},
    {"id":3,  "title":"Building REST APIs with FastAPI",     "category":"Programming", "tags":"python fastapi api backend web server",              "author":"Alice",  "reads":3100},
    {"id":4,  "title":"Intro to Pandas for Data Analysis",  "category":"Data Science","tags":"python pandas dataframe data analysis tutorial",     "author":"Carol",  "reads":5500},
    {"id":5,  "title":"Machine Learning Model Evaluation",  "category":"AI/ML",       "tags":"machine learning metrics accuracy evaluation",       "author":"Bob",    "reads":4700},
    {"id":6,  "title":"CSS Grid & Flexbox Mastery",         "category":"Web Dev",     "tags":"css html frontend layout responsive design",         "author":"Dave",   "reads":2900},
    {"id":7,  "title":"React Hooks Deep Dive",              "category":"Web Dev",     "tags":"react javascript frontend hooks components",         "author":"Eve",    "reads":5200},
    {"id":8,  "title":"NLP Basics",                        "category":"AI/ML",       "tags":"nlp text processing machine learning python",        "author":"Bob",    "reads":3800},
    {"id":9,  "title":"PostgreSQL Performance Tuning",      "category":"Databases",   "tags":"sql postgresql database performance indexing",       "author":"Frank",  "reads":2400},
    {"id":10, "title":"Docker for Beginners",               "category":"DevOps",      "tags":"docker containers devops deployment linux",          "author":"Grace",  "reads":6100},
    {"id":11, "title":"Data Visualization with Matplotlib", "category":"Data Science","tags":"python matplotlib visualization charts graphs",      "author":"Carol",  "reads":3400},
    {"id":12, "title":"Kubernetes Orchestration Guide",     "category":"DevOps",      "tags":"kubernetes docker devops containers orchestration",  "author":"Grace",  "reads":4100},
    {"id":13, "title":"TypeScript for React Developers",    "category":"Web Dev",     "tags":"typescript react javascript frontend types",         "author":"Eve",    "reads":4600},
    {"id":14, "title":"Scikit-learn Classification",        "category":"AI/ML",       "tags":"sklearn machine learning classification python",     "author":"Bob",    "reads":5100},
    {"id":15, "title":"MongoDB vs PostgreSQL",              "category":"Databases",   "tags":"mongodb nosql sql database comparison",              "author":"Frank",  "reads":3700},
    {"id":16, "title":"Git & GitHub Best Practices",        "category":"DevOps",      "tags":"git github version control collaboration workflow",   "author":"Grace",  "reads":7200},
    {"id":17, "title":"Feature Engineering for ML",         "category":"AI/ML",       "tags":"feature engineering machine learning data science",  "author":"Carol",  "reads":4300},
    {"id":18, "title":"Vue.js vs React",                   "category":"Web Dev",     "tags":"vue react javascript frontend comparison framework",  "author":"Dave",   "reads":5800},
    {"id":19, "title":"Python Decorators Explained",        "category":"Programming", "tags":"python decorators functions advanced patterns",      "author":"Alice",  "reads":3200},
    {"id":20, "title":"Time Series Forecasting",           "category":"Data Science","tags":"time series forecasting python pandas statistics",    "author":"Carol",  "reads":4900},
]
BLOGS_DF = pd.DataFrame(BLOGS)

CATEGORIES = ["Programming","AI/ML","Data Science","Web Dev","DevOps","Databases"]

CAT_COLOR = {
    "AI/ML":        ("#EDE9FF","#5B4ECC"),
    "Data Science": ("#E0F5ED","#147A53"),
    "Programming":  ("#FFF0EA","#B04520"),
    "Web Dev":      ("#E6F1FB","#185FA5"),
    "DevOps":       ("#FFF8E1","#8A5E00"),
    "Databases":    ("#FCE8F0","#8A1F4C"),
}

# Seed users always present
SEED_USERS = {
    "U1":{"name":"Priya",  "interests":["AI/ML","Data Science"],     "ratings":{1:4,2:5,3:3,4:5,5:5,6:1,7:2,8:5,9:1,10:2,11:4,12:1,13:2,14:5,15:1,16:2,17:5,18:2,19:3,20:5}},
    "U2":{"name":"Rohan",  "interests":["Web Dev","Programming"],    "ratings":{1:5,2:2,3:5,4:2,5:2,6:5,7:5,8:2,9:2,10:3,11:2,12:3,13:5,14:2,15:2,16:4,17:2,18:5,19:5,20:2}},
    "U3":{"name":"Sara",   "interests":["DevOps","Databases"],       "ratings":{1:2,2:2,3:2,4:2,5:2,6:2,7:2,8:2,9:5,10:5,11:2,12:5,13:2,14:2,15:5,16:5,17:2,18:2,19:2,20:2}},
    "U4":{"name":"Aditya", "interests":["AI/ML","Programming"],      "ratings":{1:5,2:4,3:4,4:4,5:5,6:2,7:3,8:4,9:2,10:2,11:3,12:2,13:3,14:5,15:2,16:2,17:4,18:3,19:5,20:3}},
    "U5":{"name":"Meera",  "interests":["Data Science","Web Dev"],   "ratings":{1:3,2:3,3:2,4:5,5:3,6:4,7:4,8:3,9:2,10:2,11:5,12:2,13:4,14:3,15:2,16:2,17:4,18:5,19:3,20:5}},
    "U6":{"name":"Vikram", "interests":["Databases","DevOps"],       "ratings":{1:2,2:2,3:2,4:2,5:2,6:2,7:2,8:2,9:5,10:4,11:2,12:5,13:2,14:2,15:5,16:4,17:2,18:2,19:2,20:2}},
    "U7":{"name":"Nisha",  "interests":["Programming","AI/ML"],      "ratings":{1:5,2:4,3:4,4:3,5:4,6:2,7:2,8:4,9:2,10:2,11:3,12:2,13:2,14:4,15:2,16:2,17:3,18:2,19:5,20:3}},
}

def get_users():
    if "users_db" not in st.session_state:
        st.session_state.users_db = {k: dict(v) for k, v in SEED_USERS.items()}
    return st.session_state.users_db

def save_user(uid, data):
    get_users()[uid] = data

def next_uid():
    users = get_users()
    custom = [k for k in users if k.startswith("C")]
    return f"C{len(custom)+1}"

def badge(cat):
    bg, fg = CAT_COLOR.get(cat, ("#eee","#333"))
    return f'<span class="badge" style="background:{bg};color:{fg}">{cat}</span>'

def match_bar(score):
    pct = int(score * 100)
    return (f'<div style="display:flex;align-items:center;gap:10px;margin-top:8px">'
            f'<div class="match-wrap"><div class="match-fill" style="width:{pct}%"></div></div>'
            f'<span style="font-size:12px;color:#888;min-width:65px">Score: {score:.2f}</span></div>')

def avatar_color(name):
    colors = ["#4F8EF7","#E8526A","#47B881","#F5A623","#9B59B6","#1ABC9C","#E67E22"]
    return colors[hash(name) % len(colors)]

# ── Algorithms ──────────────────────────────────────────────────────
def build_ratings_df(users):
    all_ids = list(range(1, 21))
    data = {"blog_id": all_ids}
    for uid, udata in users.items():
        data[uid] = [udata["ratings"].get(bid, 0) for bid in all_ids]
    return pd.DataFrame(data).set_index("blog_id")

def content_based(blog_id, top_n=8):
    df = BLOGS_DF.copy()
    df["content"] = df["tags"] + " " + df["category"].str.lower()
    mat = cosine_similarity(TfidfVectorizer(stop_words="english").fit_transform(df["content"]))
    idx = df[df["id"] == blog_id].index[0]
    scores = sorted(enumerate(mat[idx]), key=lambda x: x[1], reverse=True)
    return [(df.iloc[i]["id"], round(s, 3)) for i, s in scores if df.iloc[i]["id"] != blog_id][:top_n]

def collaborative(user_id, ratings_df, top_n=8):
    if user_id not in ratings_df.columns:
        return []
    sim = pd.DataFrame(cosine_similarity(ratings_df.T), index=ratings_df.columns, columns=ratings_df.columns)
    top_users = sim[user_id].drop(user_id).nlargest(3)
    if top_users.sum() == 0:
        return []
    weighted = sum(ratings_df[u] * w for u, w in top_users.items())
    predicted = weighted / top_users.sum()
    candidates = predicted[ratings_df[user_id] < 3].nlargest(top_n)
    return [(bid, round(s, 3)) for bid, s in candidates.items()]

def hybrid(blog_id, user_id, ratings_df, top_n=5, alpha=0.5):
    cb = dict(content_based(blog_id, 15))
    cf = dict(collaborative(user_id, ratings_df, 15))
    all_ids = set(cb) | set(cf)
    cb_max = max(cb.values(), default=1) or 1
    cf_max = max(cf.values(), default=1) or 1
    scored = [(bid, round(alpha*(cb.get(bid,0)/cb_max) + (1-alpha)*(cf.get(bid,0)/cf_max), 3))
              for bid in all_ids]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]

# ── Session state init ──────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state.page = "login"
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "onboard_step" not in st.session_state:
    st.session_state.onboard_step = 0
if "onboard_blogs" not in st.session_state:
    # Pick 2 blogs per category for onboarding = 12 blogs
    picks = []
    for cat in CATEGORIES:
        cat_blogs = [b for b in BLOGS if b["category"] == cat][:2]
        picks.extend(cat_blogs)
    st.session_state.onboard_blogs = picks

def go(page):
    st.session_state.page = page
    st.rerun()

# ── Nav bar ─────────────────────────────────────────────────────────
def navbar():
    users = get_users()
    cu = st.session_state.current_user
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown('<span class="brand">Blog<span>Rec</span></span>', unsafe_allow_html=True)
    with c2:
        if cu:
            uname = users[cu]["name"]
            cols = st.columns([1,1,1,1])
            with cols[0]:
                if st.button("🏠 Home"):
                    go("recommend")
            with cols[1]:
                if st.button("👤 Profile"):
                    go("profile")
            with cols[2]:
                if st.button("📊 Dashboard"):
                    go("dashboard")
            with cols[3]:
                if st.button("⎋ Logout"):
                    st.session_state.current_user = None
                    go("login")
    st.markdown('<hr class="divider">', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# PAGE: LOGIN / REGISTER
# ════════════════════════════════════════════════════════════════════
def page_login():
    st.markdown('<div style="text-align:center;padding:1rem 0 0.5rem">', unsafe_allow_html=True)
    st.markdown('<span class="brand" style="font-size:36px">Blog<span>Rec</span></span>', unsafe_allow_html=True)
    st.markdown('<p style="color:#888;font-size:15px;margin-top:4px">Personalised blog recommendations for you</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    tab_login, tab_register = st.tabs(["🔑  Sign In", "✨  Create Account"])

    # ── Sign In ──
    with tab_login:
        st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
        users = get_users()
        name_to_uid = {v["name"]: k for k, v in users.items()}
        chosen = st.selectbox("Select your account", ["— choose —"] + list(name_to_uid.keys()))
        if st.button("Sign In →", use_container_width=True):
            if chosen == "— choose —":
                st.error("Please select an account.")
            else:
                st.session_state.current_user = name_to_uid[chosen]
                go("recommend")

    # ── Register ──
    with tab_register:
        st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
        new_name = st.text_input("Your name", placeholder="e.g. Kavya")
        st.markdown("**Pick your interest areas** (select at least one)")
        cols = st.columns(3)
        selected_cats = []
        for i, cat in enumerate(CATEGORIES):
            bg, fg = CAT_COLOR[cat]
            with cols[i % 3]:
                if st.checkbox(cat, key=f"reg_cat_{cat}"):
                    selected_cats.append(cat)

        if st.button("Create Account & Continue →", use_container_width=True):
            if not new_name.strip():
                st.error("Please enter your name.")
            elif not selected_cats:
                st.error("Pick at least one interest.")
            else:
                users = get_users()
                # check duplicate name
                existing = [v["name"].lower() for v in users.values()]
                if new_name.strip().lower() in existing:
                    st.error(f"Name '{new_name.strip()}' already taken. Choose another.")
                else:
                    uid = next_uid()
                    save_user(uid, {
                        "name": new_name.strip(),
                        "interests": selected_cats,
                        "ratings": {},
                    })
                    st.session_state.current_user = uid
                    st.session_state.onboard_step = 0
                    go("onboard")


# ════════════════════════════════════════════════════════════════════
# PAGE: ONBOARDING — rate sample posts
# ════════════════════════════════════════════════════════════════════
def page_onboard():
    users = get_users()
    cu = st.session_state.current_user
    udata = users[cu]
    blogs = st.session_state.onboard_blogs

    # Filter to user's interested categories first, then fill others
    interest_blogs = [b for b in blogs if b["category"] in udata["interests"]]
    other_blogs    = [b for b in blogs if b["category"] not in udata["interests"]]
    ordered = interest_blogs + other_blogs

    total = len(ordered)
    step  = st.session_state.onboard_step
    CHUNK = 4  # show 4 blogs per step

    start = step * CHUNK
    end   = min(start + CHUNK, total)
    current_chunk = ordered[start:end]
    is_last = end >= total

    # Progress
    progress_pct = int((start / total) * 100)
    page_num     = step + 1
    total_pages  = (total + CHUNK - 1) // CHUNK

    st.markdown(f"""
    <div class="onboard-header">
      <div class="step-pill">Step 2 of 3 — Set Your Preferences</div>
      <h2 style="margin:8px 0 4px">Tell us what you like</h2>
      <p style="color:#888;font-size:14px">Rate these blog posts so we can personalise your feed.<br>
         Page {page_num} of {total_pages}</p>
      <div class="progress-bar"><div class="progress-fill" style="width:{progress_pct}%"></div></div>
    </div>
    """, unsafe_allow_html=True)

    for b in current_chunk:
        bg, fg = CAT_COLOR.get(b["category"], ("#eee","#333"))
        current_rating = udata["ratings"].get(b["id"], 0)

        st.markdown(f"""
        <div class="blog-card">
          <div class="blog-title">{b['title']}</div>
          <div class="blog-meta">{badge(b['category'])} &nbsp; by {b['author']} &nbsp;·&nbsp; 👀 {b['reads']:,} reads</div>
        </div>
        """, unsafe_allow_html=True)

        rating = st.select_slider(
            f"Rate: {b['title']}",
            options=[0,1,2,3,4,5],
            value=current_rating,
            format_func=lambda x: ["Skip","★","★★","★★★","★★★★","★★★★★"][x],
            key=f"rate_{b['id']}",
            label_visibility="collapsed",
        )
        udata["ratings"][b["id"]] = rating
        st.markdown('<div style="height:4px"></div>', unsafe_allow_html=True)

    save_user(cu, udata)

    col1, col2 = st.columns([1, 1])
    with col1:
        if step > 0:
            if st.button("← Back", use_container_width=True):
                st.session_state.onboard_step -= 1
                st.rerun()
    with col2:
        label = "Finish & Get Recommendations →" if is_last else f"Next ({page_num}/{total_pages}) →"
        if st.button(label, use_container_width=True, type="primary"):
            if is_last:
                go("recommend")
            else:
                st.session_state.onboard_step += 1
                st.rerun()

    st.caption("You can always update your ratings later from your Profile page.")


# ════════════════════════════════════════════════════════════════════
# PAGE: RECOMMENDATIONS
# ════════════════════════════════════════════════════════════════════
def page_recommend():
    navbar()
    users = get_users()
    cu    = st.session_state.current_user
    udata = users[cu]
    ratings_df = build_ratings_df(users)

    st.markdown(f"### 👋 Welcome back, {udata['name']}!")
    st.markdown(
        f'<div class="info-box">Your interests: '
        + " ".join(badge(c) for c in udata["interests"])
        + f'&nbsp; · &nbsp; <b>{len([v for v in udata["ratings"].values() if v>0])}</b> posts rated</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.6, 1])
    with col1:
        st.markdown("**Explore from** (select a post you've read):")
        blog_titles = {b["title"]: b["id"] for b in BLOGS}
        sel_title = st.selectbox("Blog", list(blog_titles.keys()), label_visibility="collapsed")
        blog_id = blog_titles[sel_title]
    with col2:
        st.markdown("**Method:**")
        method = st.selectbox("Method", ["🔀 Hybrid","📄 Content-Based","👥 Collaborative"], label_visibility="collapsed")

    alpha = 0.5
    if "Hybrid" in method:
        alpha = st.slider("Topic match  ←——→  User match", 0.0, 1.0, 0.5, 0.1)

    top_n = st.slider("Recommendations to show", 3, 8, 5)
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    st.markdown("### 🎯 Recommended for you")

    if "Hybrid" in method:
        results = hybrid(blog_id, cu, ratings_df, top_n, alpha)
    elif "Content" in method:
        results = [(bid, s) for bid, s in content_based(blog_id, top_n)]
    else:
        results = collaborative(cu, ratings_df, top_n)

    if not results:
        st.info("Rate more posts in your Profile to get personalised collaborative recommendations!")
        results = content_based(blog_id, top_n)

    rated_now = {}  # track any new ratings made on this page

    for rank, (bid, score) in enumerate(results, 1):
        b = next(x for x in BLOGS if x["id"] == bid)
        ur = udata["ratings"].get(bid, 0)

        st.markdown(f"""
        <div class="rec-card">
          <div class="rec-rank">Recommendation #{rank}</div>
          <div class="rec-title">{b['title']}</div>
          <div class="rec-meta">{badge(b['category'])} &nbsp; by {b['author']} &nbsp;·&nbsp; 👀 {b['reads']:,} reads</div>
          {match_bar(score)}
        </div>
        """, unsafe_allow_html=True)

        new_r = st.select_slider(
            f"Your rating for #{rank}",
            options=[0,1,2,3,4,5],
            value=ur,
            format_func=lambda x: ["Not rated","★","★★","★★★","★★★★","★★★★★"][x],
            key=f"rec_rate_{bid}_{rank}",
            label_visibility="visible",
        )
        if new_r != ur:
            rated_now[bid] = new_r

    if rated_now:
        for bid, r in rated_now.items():
            udata["ratings"][bid] = r
        save_user(cu, udata)
        st.success(f"✅ Saved {len(rated_now)} rating(s)!")


# ════════════════════════════════════════════════════════════════════
# PAGE: PROFILE
# ════════════════════════════════════════════════════════════════════
def page_profile():
    navbar()
    users = get_users()
    cu    = st.session_state.current_user
    udata = users[cu]

    col1, col2 = st.columns([1,3])
    with col1:
        color = avatar_color(udata["name"])
        initials = "".join(w[0].upper() for w in udata["name"].split()[:2])
        st.markdown(f"""
        <div style="width:80px;height:80px;border-radius:50%;background:{color};
             display:flex;align-items:center;justify-content:center;
             font-size:28px;font-weight:700;color:#fff;margin:8px 0">{initials}</div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"### {udata['name']}")
        st.markdown(" ".join(badge(c) for c in udata["interests"]), unsafe_allow_html=True)
        rated_count = len([v for v in udata["ratings"].values() if v > 0])
        avg = np.mean([v for v in udata["ratings"].values() if v > 0]) if rated_count else 0
        st.markdown(f'<span style="font-size:13px;color:#888">{rated_count} posts rated · avg {avg:.1f}★</span>', unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Edit interests
    with st.expander("✏️ Edit Interests"):
        new_interests = []
        cols = st.columns(3)
        for i, cat in enumerate(CATEGORIES):
            with cols[i % 3]:
                if st.checkbox(cat, value=cat in udata["interests"], key=f"prof_cat_{cat}"):
                    new_interests.append(cat)
        if st.button("Save Interests"):
            if not new_interests:
                st.error("Select at least one interest.")
            else:
                udata["interests"] = new_interests
                save_user(cu, udata)
                st.success("Interests updated!")
                st.rerun()

    st.markdown("### ⭐ Your Ratings")
    st.markdown("Update how you feel about any post:")

    changes = {}
    for cat in CATEGORIES:
        cat_blogs = [b for b in BLOGS if b["category"] == cat]
        rated = [b for b in cat_blogs if udata["ratings"].get(b["id"], 0) > 0]
        if not rated:
            continue
        bg, fg = CAT_COLOR[cat]
        st.markdown(f'<div style="margin:16px 0 8px">{badge(cat)}</div>', unsafe_allow_html=True)
        for b in rated:
            cur = udata["ratings"].get(b["id"], 0)
            new_r = st.select_slider(
                b["title"],
                options=[0,1,2,3,4,5],
                value=cur,
                format_func=lambda x: ["Remove","★","★★","★★★","★★★★","★★★★★"][x],
                key=f"profile_rate_{b['id']}",
            )
            if new_r != cur:
                changes[b["id"]] = new_r

    if changes:
        for bid, r in changes.items():
            if r == 0:
                udata["ratings"].pop(bid, None)
            else:
                udata["ratings"][bid] = r
        save_user(cu, udata)
        st.success(f"✅ Saved {len(changes)} change(s)!")
        st.rerun()

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown("### 📚 Rate More Posts")
    st.markdown("Find posts you haven't rated yet:")

    unrated = [b for b in BLOGS if udata["ratings"].get(b["id"], 0) == 0]
    if not unrated:
        st.success("You've rated all posts! Great job 🎉")
    else:
        show_cat = st.selectbox("Filter by category", ["All"] + CATEGORIES)
        if show_cat != "All":
            unrated = [b for b in unrated if b["category"] == show_cat]

        new_changes = {}
        for b in unrated[:8]:
            st.markdown(f"""
            <div class="blog-card">
              <div class="blog-title">{b['title']}</div>
              <div class="blog-meta">{badge(b['category'])} &nbsp; by {b['author']}</div>
            </div>
            """, unsafe_allow_html=True)
            r = st.select_slider(
                f"Rate {b['title']}",
                options=[0,1,2,3,4,5],
                value=0,
                format_func=lambda x: ["Skip","★","★★","★★★","★★★★","★★★★★"][x],
                key=f"new_rate_{b['id']}",
                label_visibility="collapsed",
            )
            if r > 0:
                new_changes[b["id"]] = r

        if new_changes:
            for bid, r in new_changes.items():
                udata["ratings"][bid] = r
            save_user(cu, udata)
            st.success(f"✅ Rated {len(new_changes)} new post(s)!")
            st.rerun()

    if st.button("🔄 Re-do Onboarding"):
        st.session_state.onboard_step = 0
        go("onboard")


# ════════════════════════════════════════════════════════════════════
# PAGE: ADMIN DASHBOARD
# ════════════════════════════════════════════════════════════════════
def page_dashboard():
    navbar()
    users = get_users()

    st.markdown("### 📊 User Dashboard")
    st.markdown('<p style="color:#888;font-size:14px">Overview of all registered users and their activity</p>', unsafe_allow_html=True)

    # Stats row
    total_users   = len(users)
    total_ratings = sum(len([v for v in u["ratings"].values() if v > 0]) for u in users.values())
    new_users     = len([u for u in users if u.startswith("C")])
    avg_rated     = total_ratings / total_users if total_users else 0

    c1,c2,c3,c4 = st.columns(4)
    for col, num, label in [
        (c1, total_users,         "Total Users"),
        (c2, total_ratings,       "Total Ratings"),
        (c3, new_users,           "New Accounts"),
        (c4, f"{avg_rated:.1f}",  "Avg Ratings/User"),
    ]:
        with col:
            st.markdown(f"""
            <div class="stat-box">
              <div class="stat-num">{num}</div>
              <div class="stat-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # User list
    st.markdown("### 👥 All Users")
    for uid, udata in users.items():
        color    = avatar_color(udata["name"])
        initials = "".join(w[0].upper() for w in udata["name"].split()[:2])
        rated    = len([v for v in udata["ratings"].values() if v > 0])
        avg_r    = np.mean([v for v in udata["ratings"].values() if v > 0]) if rated else 0
        is_new   = uid.startswith("C")

        interests_html = " ".join(badge(c) for c in udata["interests"])
        new_tag = '<span style="background:#E8F8F0;color:#147A53;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:600">NEW</span>' if is_new else ""

        st.markdown(f"""
        <div class="user-row">
          <div class="avatar" style="background:{color}">{initials}</div>
          <div style="flex:1">
            <div style="font-weight:600;font-size:15px;color:#1a1a1a">{udata['name']} &nbsp; {new_tag}</div>
            <div style="font-size:12px;color:#888;margin:3px 0">{uid} &nbsp;·&nbsp; {rated} posts rated &nbsp;·&nbsp; avg {avg_r:.1f}★</div>
            <div style="margin-top:5px">{interests_html}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Category popularity
    st.markdown("### 📈 Category Popularity")
    cat_totals = {}
    for udata in users.values():
        for bid, r in udata["ratings"].items():
            if r > 0:
                b = next((x for x in BLOGS if x["id"] == bid), None)
                if b:
                    cat_totals[b["category"]] = cat_totals.get(b["category"], 0) + r

    if cat_totals:
        max_val = max(cat_totals.values())
        for cat in CATEGORIES:
            val = cat_totals.get(cat, 0)
            pct = int((val / max_val) * 100) if max_val else 0
            bg, fg = CAT_COLOR.get(cat, ("#eee","#333"))
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:14px;margin-bottom:10px">
              <div style="min-width:130px">{badge(cat)}</div>
              <div style="flex:1;background:#EEF2FF;border-radius:6px;height:10px">
                <div style="width:{pct}%;background:{fg};height:10px;border-radius:6px;transition:width .4s"></div>
              </div>
              <div style="font-size:13px;color:#888;min-width:40px">({val})</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # Ratings matrix
    st.markdown("### 🧮 Full Ratings Matrix")
    st.caption("Rows = blog posts · Columns = users · Values = ratings (1–5, 0 = not rated)")
    ratings_df = build_ratings_df(users)
    st.dataframe(ratings_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════════
# ROUTER
# ════════════════════════════════════════════════════════════════════
page = st.session_state.page
cu   = st.session_state.current_user

if page == "login":
    page_login()
elif page == "onboard" and cu:
    page_onboard()
elif page == "recommend" and cu:
    page_recommend()
elif page == "profile" and cu:
    page_profile()
elif page == "dashboard" and cu:
    page_dashboard()
else:
    go("login")
"""
🎯 Odds to xG Converter & Exact Score Predictor
================================================
A sophisticated Streamlit application that converts 1X2 betting odds
to Expected Goals (xG) using Poisson distribution optimization
and predicts the most probable exact scores.

NO SCIPY REQUIRED - Pure Python/NumPy implementation
"""

import streamlit as st
import numpy as np
import pandas as pd
import math

# ========================
# CONFIGURATION
# ========================
st.set_page_config(
    page_title="⚽ Odds to xG Converter",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================
# CUSTOM CSS STYLING
# ========================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;700;900&family=Rajdhani:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    .main-header {
        font-family: 'Orbitron', monospace;
        font-size: 3rem;
        font-weight: 900;
        background: linear-gradient(90deg, #00f5d4, #00bbf9, #9b5de5, #f15bb5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 0 0 30px rgba(0, 245, 212, 0.3);
    }
    
    .sub-header {
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.2rem;
        color: #8892b0;
        text-align: center;
        margin-bottom: 2rem;
        letter-spacing: 3px;
    }
    
    .metric-card {
        background: linear-gradient(145deg, rgba(26, 26, 46, 0.9), rgba(22, 33, 62, 0.9));
        border: 1px solid rgba(0, 245, 212, 0.3);
        border-radius: 20px;
        padding: 1.5rem;
        margin: 0.5rem 0;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    
    .xg-value {
        font-family: 'Orbitron', monospace;
        font-size: 3.5rem;
        font-weight: 900;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .xg-home {
        color: #00f5d4;
        text-shadow: 0 0 20px rgba(0, 245, 212, 0.5);
    }
    
    .xg-away {
        color: #f15bb5;
        text-shadow: 0 0 20px rgba(241, 91, 181, 0.5);
    }
    
    .xg-label {
        font-family: 'Rajdhani', sans-serif;
        font-size: 1rem;
        color: #64ffda;
        text-align: center;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    .score-card {
        background: linear-gradient(145deg, rgba(0, 245, 212, 0.1), rgba(155, 93, 229, 0.1));
        border: 2px solid;
        border-image: linear-gradient(90deg, #00f5d4, #9b5de5) 1;
        border-radius: 15px;
        padding: 1.2rem;
        margin: 0.8rem 0;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .score-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 40px rgba(0, 245, 212, 0.2);
    }
    
    .score-text {
        font-family: 'Orbitron', monospace;
        font-size: 2.5rem;
        font-weight: 900;
        color: #ffffff;
        text-shadow: 0 0 15px rgba(255, 255, 255, 0.3);
    }
    
    .prob-text {
        font-family: 'Rajdhani', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #00f5d4;
    }
    
    .rank-badge {
        display: inline-block;
        width: 35px;
        height: 35px;
        line-height: 35px;
        border-radius: 50%;
        font-family: 'Orbitron', monospace;
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 0.5rem;
    }
    
    .rank-1 { background: linear-gradient(135deg, #ffd700, #ffaa00); color: #000; }
    .rank-2 { background: linear-gradient(135deg, #c0c0c0, #a8a8a8); color: #000; }
    .rank-3 { background: linear-gradient(135deg, #cd7f32, #b8860b); color: #000; }
    .rank-4 { background: linear-gradient(135deg, #9b5de5, #7b2cbf); color: #fff; }
    
    .section-title {
        font-family: 'Orbitron', monospace;
        font-size: 1.5rem;
        font-weight: 700;
        color: #00bbf9;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid rgba(0, 187, 249, 0.3);
    }
    
    .prob-matrix-cell {
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.9rem;
    }
    
    .info-box {
        background: rgba(0, 187, 249, 0.1);
        border-left: 4px solid #00bbf9;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 10px 10px 0;
        font-family: 'Rajdhani', sans-serif;
    }
    
    .stNumberInput > div > div > input {
        background-color: rgba(26, 26, 46, 0.8) !important;
        color: #ffffff !important;
        border: 1px solid rgba(0, 245, 212, 0.3) !important;
        border-radius: 10px !important;
        font-family: 'Rajdhani', sans-serif !important;
        font-size: 1.2rem !important;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #00f5d4, #00bbf9) !important;
        color: #0a0a0a !important;
        font-family: 'Orbitron', monospace !important;
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 0.75rem 2rem !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase !important;
        letter-spacing: 2px !important;
    }
    
    .stButton > button:hover {
        transform: scale(1.05) !important;
        box-shadow: 0 10px 40px rgba(0, 245, 212, 0.4) !important;
    }
    
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(10, 10, 10, 0.95), rgba(26, 26, 46, 0.95));
        border-right: 1px solid rgba(0, 245, 212, 0.2);
    }
    
    .sidebar-title {
        font-family: 'Orbitron', monospace;
        font-size: 1.3rem;
        color: #00f5d4;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ========================
# PURE PYTHON MATHEMATICAL FUNCTIONS (NO SCIPY)
# ========================

def poisson_pmf(k: int, lam: float) -> float:
    """
    Calculate Poisson probability mass function.
    P(X = k) = (λ^k * e^(-λ)) / k!
    
    Pure Python implementation without scipy.
    """
    if lam <= 0:
        return 0.0 if k > 0 else 1.0
    if k < 0:
        return 0.0
    
    # Use log to avoid overflow for large values
    log_pmf = k * math.log(lam) - lam - math.lgamma(k + 1)
    return math.exp(log_pmf)


def odds_to_probability(odds: float) -> float:
    """Convert decimal odds to implied probability."""
    return 1 / odds if odds > 0 else 0


def remove_overround(probs: dict) -> dict:
    """Remove bookmaker margin to get true probabilities."""
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()}


def calculate_match_probs(xg_home: float, xg_away: float, max_goals: int = 10) -> dict:
    """
    Calculate 1X2 probabilities from xG values using Poisson distribution.
    
    Returns dict with home_win, draw, away_win probabilities.
    """
    home_win = 0.0
    draw = 0.0
    away_win = 0.0
    
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            prob = poisson_pmf(h, xg_home) * poisson_pmf(a, xg_away)
            if h > a:
                home_win += prob
            elif h == a:
                draw += prob
            else:
                away_win += prob
    
    return {
        'home_win': home_win,
        'draw': draw,
        'away_win': away_win
    }


def objective_function(xg_home: float, xg_away: float, target_probs: dict) -> float:
    """
    Objective function to minimize - sum of squared differences
    between calculated and target probabilities.
    """
    if xg_home <= 0 or xg_away <= 0:
        return 1e10
    
    calc_probs = calculate_match_probs(xg_home, xg_away)
    
    error = (
        (calc_probs['home_win'] - target_probs['home_win']) ** 2 +
        (calc_probs['draw'] - target_probs['draw']) ** 2 +
        (calc_probs['away_win'] - target_probs['away_win']) ** 2
    )
    
    return error


def grid_search_optimize(target_probs: dict, 
                         xg_range: tuple = (0.3, 4.0), 
                         initial_step: float = 0.2,
                         refinement_steps: int = 3) -> tuple:
    """
    Custom grid search optimization to find optimal xG values.
    Uses iterative refinement for accuracy without scipy.
    
    This replaces scipy.optimize.minimize with a pure Python approach.
    """
    best_xg_home = 1.5
    best_xg_away = 1.5
    best_error = float('inf')
    
    min_xg, max_xg = xg_range
    step = initial_step
    
    # Iterative refinement
    for refinement in range(refinement_steps):
        # Define search range around current best
        if refinement == 0:
            home_range = np.arange(min_xg, max_xg + step, step)
            away_range = np.arange(min_xg, max_xg + step, step)
        else:
            # Narrow search around best found values
            home_range = np.arange(
                max(min_xg, best_xg_home - step * 3),
                min(max_xg, best_xg_home + step * 3) + step,
                step
            )
            away_range = np.arange(
                max(min_xg, best_xg_away - step * 3),
                min(max_xg, best_xg_away + step * 3) + step,
                step
            )
        
        # Grid search
        for xg_h in home_range:
            for xg_a in away_range:
                error = objective_function(xg_h, xg_a, target_probs)
                if error < best_error:
                    best_error = error
                    best_xg_home = xg_h
                    best_xg_away = xg_a
        
        # Reduce step size for next refinement
        step = step / 4
    
    return best_xg_home, best_xg_away, best_error


def nelder_mead_simple(target_probs: dict, 
                       initial_home: float = 1.5, 
                       initial_away: float = 1.5,
                       max_iter: int = 500,
                       tol: float = 1e-6) -> tuple:
    """
    Simplified Nelder-Mead optimization without scipy.
    Finds xG values that minimize the objective function.
    """
    # Initialize simplex (3 points for 2D optimization)
    simplex = [
        [initial_home, initial_away],
        [initial_home + 0.5, initial_away],
        [initial_home, initial_away + 0.5]
    ]
    
    def f(point):
        return objective_function(point[0], point[1], target_probs)
    
    alpha = 1.0  # Reflection
    gamma = 2.0  # Expansion
    rho = 0.5    # Contraction
    sigma = 0.5  # Shrink
    
    for iteration in range(max_iter):
        # Sort simplex by function values
        simplex.sort(key=f)
        
        best = simplex[0]
        worst = simplex[-1]
        second_worst = simplex[-2]
        
        # Check convergence
        if f(best) < tol:
            break
        
        # Calculate centroid (excluding worst point)
        centroid = [
            (simplex[0][0] + simplex[1][0]) / 2,
            (simplex[0][1] + simplex[1][1]) / 2
        ]
        
        # Reflection
        reflected = [
            max(0.1, centroid[0] + alpha * (centroid[0] - worst[0])),
            max(0.1, centroid[1] + alpha * (centroid[1] - worst[1]))
        ]
        
        f_reflected = f(reflected)
        f_best = f(best)
        f_second_worst = f(second_worst)
        f_worst = f(worst)
        
        if f_best <= f_reflected < f_second_worst:
            simplex[-1] = reflected
        elif f_reflected < f_best:
            # Expansion
            expanded = [
                max(0.1, centroid[0] + gamma * (reflected[0] - centroid[0])),
                max(0.1, centroid[1] + gamma * (reflected[1] - centroid[1]))
            ]
            if f(expanded) < f_reflected:
                simplex[-1] = expanded
            else:
                simplex[-1] = reflected
        else:
            # Contraction
            contracted = [
                max(0.1, centroid[0] + rho * (worst[0] - centroid[0])),
                max(0.1, centroid[1] + rho * (worst[1] - centroid[1]))
            ]
            if f(contracted) < f_worst:
                simplex[-1] = contracted
            else:
                # Shrink
                for i in range(1, len(simplex)):
                    simplex[i] = [
                        max(0.1, best[0] + sigma * (simplex[i][0] - best[0])),
                        max(0.1, best[1] + sigma * (simplex[i][1] - best[1]))
                    ]
    
    simplex.sort(key=f)
    return simplex[0][0], simplex[0][1], f(simplex[0])


def odds_to_xg(odds_home: float, odds_draw: float, odds_away: float) -> tuple:
    """
    Convert 1X2 odds to Expected Goals (xG) for both teams.
    
    Uses numerical optimization to find xG values that best match
    the implied probabilities from the odds.
    """
    # Convert odds to probabilities
    implied_probs = {
        'home_win': odds_to_probability(odds_home),
        'draw': odds_to_probability(odds_draw),
        'away_win': odds_to_probability(odds_away)
    }
    
    # Remove bookmaker margin
    true_probs = remove_overround(implied_probs)
    
    # Initial guess based on probability ratios
    total_prob_ratio = true_probs['home_win'] / (true_probs['away_win'] + 0.001)
    initial_home = 1.5 * (total_prob_ratio ** 0.3)
    initial_away = 1.5 / (total_prob_ratio ** 0.3)
    
    # Clamp initial values
    initial_home = max(0.3, min(4.0, initial_home))
    initial_away = max(0.3, min(4.0, initial_away))
    
    # Use Nelder-Mead optimization (pure Python)
    xg_home, xg_away, error = nelder_mead_simple(
        true_probs, 
        initial_home, 
        initial_away
    )
    
    # If error is still high, try grid search refinement
    if error > 0.001:
        xg_home_grid, xg_away_grid, error_grid = grid_search_optimize(true_probs)
        if error_grid < error:
            xg_home, xg_away, error = xg_home_grid, xg_away_grid, error_grid
    
    # Ensure positive values
    xg_home = max(0.1, xg_home)
    xg_away = max(0.1, xg_away)
    
    return xg_home, xg_away, true_probs, error


def calculate_score_probabilities(xg_home: float, xg_away: float, max_goals: int = 7) -> list:
    """
    Calculate probability matrix for all score combinations
    and return sorted list of most probable scores.
    """
    scores = []
    
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            prob = poisson_pmf(h, xg_home) * poisson_pmf(a, xg_away)
            scores.append({
                'home': h,
                'away': a,
                'probability': prob,
                'score': f"{h} - {a}"
            })
    
    # Sort by probability descending
    scores.sort(key=lambda x: x['probability'], reverse=True)
    
    return scores


def create_probability_matrix(xg_home: float, xg_away: float, max_goals: int = 5) -> pd.DataFrame:
    """Create a probability matrix dataframe for visualization."""
    matrix = np.zeros((max_goals + 1, max_goals + 1))
    
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            matrix[h][a] = poisson_pmf(h, xg_home) * poisson_pmf(a, xg_away) * 100
    
    df = pd.DataFrame(
        matrix,
        index=[f"Home {i}" for i in range(max_goals + 1)],
        columns=[f"Away {i}" for i in range(max_goals + 1)]
    )
    
    return df


# ========================
# STREAMLIT UI
# ========================

# Header
st.markdown('<h1 class="main-header">⚽ ODDS TO XG CONVERTER</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">POISSON-POWERED SCORE PREDICTION ENGINE</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown('<p class="sidebar-title">📊 ENTER MATCH ODDS</p>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
        <strong>How to use:</strong><br>
        Enter the decimal odds (1X2) from any bookmaker.
        The algorithm will convert them to Expected Goals.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Team names
    home_team = st.text_input("🏠 Home Team", value="Home", key="home_team")
    away_team = st.text_input("✈️ Away Team", value="Away", key="away_team")
    
    st.markdown("---")
    
    # Odds inputs
    st.markdown("### 📈 Decimal Odds (1X2)")
    
    col1, col2 = st.columns(2)
    with col1:
        odds_home = st.number_input(
            f"1 ({home_team} Win)",
            min_value=1.01,
            max_value=100.0,
            value=2.10,
            step=0.01,
            format="%.2f"
        )
    
    with col2:
        odds_away = st.number_input(
            f"2 ({away_team} Win)",
            min_value=1.01,
            max_value=100.0,
            value=3.50,
            step=0.01,
            format="%.2f"
        )
    
    odds_draw = st.number_input(
        "X (Draw)",
        min_value=1.01,
        max_value=100.0,
        value=3.20,
        step=0.01,
        format="%.2f"
    )
    
    st.markdown("---")
    
    # Advanced settings
    with st.expander("⚙️ Advanced Settings"):
        max_goals_display = st.slider("Max Goals for Matrix", 4, 8, 5)
        show_matrix = st.checkbox("Show Probability Matrix", value=True)
        show_methodology = st.checkbox("Show Methodology", value=False)
    
    calculate_btn = st.button("🎯 CALCULATE XG", use_container_width=True)

# Main content
if calculate_btn or 'calculated' in st.session_state:
    st.session_state['calculated'] = True
    
    # Perform calculations
    xg_home, xg_away, true_probs, error = odds_to_xg(odds_home, odds_draw, odds_away)
    
    # Calculate score probabilities
    score_probs = calculate_score_probabilities(xg_home, xg_away)
    top_4_scores = score_probs[:4]
    
    # Display xG Results
    st.markdown('<p class="section-title">📊 EXPECTED GOALS (xG)</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 0.3, 1])
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="xg-label">🏠 {home_team}</p>
            <p class="xg-value xg-home">{xg_home:.2f}</p>
            <p class="xg-label">Expected Goals</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="display: flex; align-items: center; justify-content: center; height: 100%; padding-top: 50px;">
            <span style="font-family: 'Orbitron', monospace; font-size: 2rem; color: #8892b0;">VS</span>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <p class="xg-label">✈️ {away_team}</p>
            <p class="xg-value xg-away">{xg_away:.2f}</p>
            <p class="xg-label">Expected Goals</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Implied probabilities comparison
    st.markdown('<p class="section-title">📈 PROBABILITY ANALYSIS</p>', unsafe_allow_html=True)
    
    recalc_probs = calculate_match_probs(xg_home, xg_away)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(0, 245, 212, 0.5);">
            <p class="xg-label" style="color: #00f5d4;">🏠 {home_team} Win</p>
            <p style="font-family: 'Orbitron'; font-size: 2rem; color: #00f5d4; text-align: center; margin: 0.5rem 0;">
                {true_probs['home_win']*100:.1f}%
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(255, 255, 255, 0.3);">
            <p class="xg-label" style="color: #ffffff;">🤝 Draw</p>
            <p style="font-family: 'Orbitron'; font-size: 2rem; color: #ffffff; text-align: center; margin: 0.5rem 0;">
                {true_probs['draw']*100:.1f}%
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card" style="border-color: rgba(241, 91, 181, 0.5);">
            <p class="xg-label" style="color: #f15bb5;">✈️ {away_team} Win</p>
            <p style="font-family: 'Orbitron'; font-size: 2rem; color: #f15bb5; text-align: center; margin: 0.5rem 0;">
                {true_probs['away_win']*100:.1f}%
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    # Top 4 Exact Scores
    st.markdown('<p class="section-title">🎯 TOP 4 PREDICTED EXACT SCORES</p>', unsafe_allow_html=True)
    
    cols = st.columns(4)
    rank_classes = ['rank-1', 'rank-2', 'rank-3', 'rank-4']
    medals = ['🥇', '🥈', '🥉', '4️⃣']
    
    for i, (col, score_data) in enumerate(zip(cols, top_4_scores)):
        with col:
            st.markdown(f"""
            <div class="score-card">
                <div class="rank-badge {rank_classes[i]}">{i+1}</div>
                <p style="font-size: 0.9rem; color: #8892b0; margin: 0;">{medals[i]}</p>
                <p class="score-text">{score_data['score']}</p>
                <p class="prob-text">{score_data['probability']*100:.2f}%</p>
                <p style="font-family: 'Rajdhani'; color: #64ffda; font-size: 0.85rem;">
                    {home_team} {score_data['home']} - {score_data['away']} {away_team}
                </p>
            </div>
            """, unsafe_allow_html=True)
    
    # Additional predicted scores (5-10)
    with st.expander("📋 View More Predicted Scores (5-15)"):
        more_scores = score_probs[4:15]
        
        scores_df = pd.DataFrame([
            {
                'Rank': i + 5,
                'Score': s['score'],
                'Probability': f"{s['probability']*100:.2f}%",
                'Home Goals': s['home'],
                'Away Goals': s['away']
            }
            for i, s in enumerate(more_scores)
        ])
        
        st.dataframe(scores_df, use_container_width=True, hide_index=True)
    
    # Probability Matrix
    if show_matrix:
        st.markdown('<p class="section-title">🔢 SCORE PROBABILITY MATRIX (%)</p>', unsafe_allow_html=True)
        
        matrix_df = create_probability_matrix(xg_home, xg_away, max_goals_display)
        
        # Rename columns and index for better display
        matrix_df.columns = [f"Away {i}" for i in range(max_goals_display + 1)]
        matrix_df.index = [f"Home {i}" for i in range(max_goals_display + 1)]
        
        # Style the dataframe
        styled_df = matrix_df.style.background_gradient(
            cmap='viridis',
            axis=None
        ).format("{:.2f}%")
        
        st.dataframe(styled_df, use_container_width=True)
        
        st.markdown("""
        <div class="info-box">
            <strong>📖 How to read:</strong> Each cell shows the probability (%) of that exact score.
            Row = Home goals, Column = Away goals. Brighter colors = higher probability.
        </div>
        """, unsafe_allow_html=True)
    
    # Methodology explanation
    if show_methodology:
        st.markdown('<p class="section-title">📚 METHODOLOGY</p>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-card">
            <h4 style="color: #00f5d4; font-family: 'Orbitron';">🧮 Mathematical Foundation</h4>
            
            <p style="color: #ccd6f6; font-family: 'Rajdhani'; line-height: 1.8;">
            <strong>1. Odds to Probability Conversion</strong><br>
            Decimal odds are converted to implied probabilities using: P = 1/Odds<br>
            The bookmaker's margin (overround) is then removed to get true probabilities.
            </p>
            
            <p style="color: #ccd6f6; font-family: 'Rajdhani'; line-height: 1.8;">
            <strong>2. Poisson Distribution Model</strong><br>
            Goals in football follow a Poisson distribution: P(k goals) = (λ^k × e^(-λ)) / k!<br>
            Where λ (lambda) is the Expected Goals (xG) for a team.
            </p>
            
            <p style="color: #ccd6f6; font-family: 'Rajdhani'; line-height: 1.8;">
            <strong>3. Numerical Optimization</strong><br>
            We use a custom Nelder-Mead optimization algorithm to find xG values that minimize<br>
            the difference between calculated probabilities (from Poisson) and odds-implied probabilities.
            </p>
            
            <p style="color: #ccd6f6; font-family: 'Rajdhani'; line-height: 1.8;">
            <strong>4. Exact Score Calculation</strong><br>
            P(Home=h, Away=a) = P(Home scores h) × P(Away scores a)<br>
            Using independent Poisson distributions for each team.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Show optimization details
        st.markdown(f"""
        <div class="info-box">
            <strong>⚙️ Optimization Details:</strong><br>
            • Algorithm: Custom Nelder-Mead + Grid Search (Pure Python)<br>
            • Convergence Error: {error:.8f}<br>
            • Model Accuracy: {max(0, 100 - error*1000):.2f}%
        </div>
        """, unsafe_allow_html=True)

else:
    # Show instructions when not calculated yet
    st.markdown("""
    <div class="metric-card" style="text-align: center; padding: 3rem;">
        <p style="font-family: 'Orbitron'; font-size: 1.5rem; color: #00f5d4; margin-bottom: 1rem;">
            👈 Enter your odds in the sidebar
        </p>
        <p style="font-family: 'Rajdhani'; font-size: 1.2rem; color: #8892b0; line-height: 1.8;">
            This tool converts betting odds (1X2) to Expected Goals (xG) using<br>
            Poisson distribution mathematics and predicts the most likely exact scores.
        </p>
        <br>
        <p style="font-family: 'Rajdhani'; color: #64ffda;">
            ✅ Enter decimal odds for Home Win, Draw, and Away Win<br>
            ✅ Click "CALCULATE XG" to see results<br>
            ✅ View predicted scores with probabilities
        </p>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 1rem;">
    <p style="font-family: 'Rajdhani'; color: #64748b; font-size: 0.9rem;">
        ⚽ Odds to xG Converter | Powered by Poisson Distribution Mathematics<br>
        <span style="color: #475569;">For educational and analytical purposes only. Not financial advice.</span>
    </p>
</div>
""", unsafe_allow_html=True)

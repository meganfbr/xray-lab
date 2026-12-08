
from pathlib import Path
import streamlit as st

from views import about, testing

ROOT = Path(__file__).resolve().parent

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="X-ray Lab",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================================
# GLOBAL CSS
# ============================================================

css_path = ROOT / "assets" / "css" / "styles.css"

if css_path.is_file():
    st.html(
        "<style>"
        + css_path.read_text(encoding="utf-8")
        + "</style>"
    )

# ============================================================
# NAVIGATION STATE
# ============================================================

PAGES = ["About Research", "Testing"]

if st.session_state.get("page") not in PAGES:
    st.session_state["page"] = "About Research"


def navigate(page):
    st.session_state["page"] = page


# ============================================================
# MODERN NAVBAR CSS
# ============================================================

st.html(
    """
    <style>

    /* Navbar container */

    .st-key-xray_nav {
        padding: 4px 0 0;
    }

    /* Brand */

    .xray-brand {
        display: flex;
        align-items: center;
        min-height: 46px;
    }

    .xray-brand-name {
        color: #191C1B;
        font-size: 24px;
        font-weight: 700;
        letter-spacing: -1px;
        white-space: nowrap;
        line-height: 1.2;
    }

    .brand-accent {
        color: #005B57;
    }

    /* Navigation buttons */

    .st-key-xray_nav button {
        background: transparent !important;
        color: #555B57 !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        min-height: 46px;
        padding: 10px 8px !important;
        white-space: nowrap;

        transition:
            color 0.2s ease,
            border-color 0.2s ease,
            background 0.2s ease;
    }

    .st-key-xray_nav button p {
        font-size: 14px !important;
        font-weight: 500;
    }

    /* Hover effect */

    .st-key-xray_nav button:hover {
        color: #005B57 !important;
        background: rgba(0, 91, 87, 0.04) !important;
    }

    /* Active navigation */

    .st-key-xray_nav
    button[data-testid="stBaseButton-primary"] {
        color: #005B57 !important;
        border-bottom: 2px solid #005B57 !important;
        background: transparent !important;
    }

    .st-key-xray_nav
    button[data-testid="stBaseButton-primary"] p {
        font-weight: 650 !important;
    }

    /* Keyboard focus */

    .st-key-xray_nav button:focus-visible {
        outline: 2px solid #005B57 !important;
        outline-offset: 2px;
    }

    /* Navbar divider */

    .xray-nav-divider {
        height: 1px;
        background: #D4D4CE;
        margin-top: 0;
        margin-bottom: 30px;
    }

    /* Responsive navbar */

    @media (max-width: 640px) {

        .st-key-xray_nav
        [data-testid="stHorizontalBlock"] {
            flex-wrap: nowrap !important;
            gap: 4px !important;
            align-items: center !important;
        }

        .st-key-xray_nav
        [data-testid="stColumn"] {
            min-width: 0 !important;
            width: auto !important;
            flex: 1 1 auto !important;
        }

        .xray-brand {
            min-height: 40px;
        }

        .xray-brand-name {
            font-size: 18px;
            letter-spacing: -0.6px;
        }

        .st-key-xray_nav button {
            padding: 6px 4px !important;
        }

        .st-key-xray_nav button p {
            font-size: 12px !important;
        }

        .xray-nav-divider {
            margin-bottom: 22px;
        }

    }

    </style>
    """
)

# ============================================================
# NAVBAR
# ============================================================

with st.container(key="xray_nav"):

    brand, research_nav, testing_nav = st.columns(
        [5, 1.8, 1.2],
        gap="small"
    )

    # --------------------------------------------------------
    # BRAND
    # --------------------------------------------------------

    with brand:

        st.html(
            """
            <div class="xray-brand">
                <span class="xray-brand-name">
                    X-ray <span class="brand-accent">Lab.</span>
                </span>
            </div>
            """
        )

    # --------------------------------------------------------
    # ABOUT RESEARCH
    # --------------------------------------------------------

    with research_nav:

        st.button(
            "About Research",
            key="nav_about",

            type=(
                "primary"
                if st.session_state["page"] == "About Research"
                else "secondary"
            ),

            width="stretch",
            on_click=navigate,
            args=("About Research",)
        )

    # --------------------------------------------------------
    # TESTING
    # --------------------------------------------------------

    with testing_nav:

        st.button(
            "Testing",
            key="nav_testing",

            type=(
                "primary"
                if st.session_state["page"] == "Testing"
                else "secondary"
            ),

            width="stretch",
            on_click=navigate,
            args=("Testing",)
        )

# ============================================================
# NAVBAR DIVIDER
# ============================================================

st.html(
    '<div class="xray-nav-divider"></div>'
)

# ============================================================
# PAGE ROUTING
# ============================================================

if st.session_state["page"] == "Testing":

    testing.render()

else:

    about.render()

# ============================================================
# FOOTER
# ============================================================

st.caption(
    "X-ray Lab · Research Prototype · "
    "Not for Clinical Diagnosis"
)

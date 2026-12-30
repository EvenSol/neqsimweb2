"""Entrypoint and dynamic page router for NeqSim Web."""

from java_runtime import configure_java_runtime

configure_java_runtime()

import streamlit as st

from app_navigation import (
    experimental_page_specs,
    stable_page_specs,
)

# Older live processes may still hold the pre-direct-link app_navigation module.
# Import the new policy from its own module instead of that cached module.
from experimental_links import is_experimental_url


EXPERIMENTAL_MODE_KEY = "experimental_mode"
EXPERIMENTAL_MODE_WIDGET_KEY = "_experimental_mode_toggle"


def get_gemini_api_key():
    """Get the Gemini API key from secrets or session state."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return st.session_state.get("gemini_api_key", "")


def make_request(question_input: str):
    """Run optional AI interpretation when it is configured and enabled."""
    if not st.session_state.get("ai_enabled", False):
        return ""
    api_key = get_gemini_api_key()
    if not api_key or not api_key.strip():
        return ""
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=question_input,
        )
        return response.text
    except Exception:
        return ""


def create_page(spec):
    """Create a Streamlit page from a navigation specification."""
    return st.Page(spec.path, title=spec.title)


def persist_experimental_mode():
    """Keep the mode selection stable while navigating between pages."""
    st.session_state[EXPERIMENTAL_MODE_KEY] = bool(
        st.session_state[EXPERIMENTAL_MODE_WIDGET_KEY]
    )


def render_navigation():
    """Register the app routes and sidebar, including on a direct Autoclave Simulator cold start."""
    experimental_pages = [create_page(spec) for spec in experimental_page_specs()]
    if EXPERIMENTAL_MODE_KEY not in st.session_state:
        st.session_state[EXPERIMENTAL_MODE_KEY] = is_experimental_url(
            st.context.url, (page.url_path for page in experimental_pages)
        )
    if EXPERIMENTAL_MODE_WIDGET_KEY not in st.session_state:
        st.session_state[EXPERIMENTAL_MODE_WIDGET_KEY] = st.session_state[
            EXPERIMENTAL_MODE_KEY
        ]

    experimental_mode = bool(st.session_state.get(EXPERIMENTAL_MODE_KEY, False))
    stable_pages = [create_page(spec) for spec in stable_page_specs()]
    if any(page.url_path == "CO2_autoclaveSimulator" for page in stable_pages):
        from app_navigation import LEGACY_AUTOCLAVE_PAGE

        stable_pages.append(
            st.Page(LEGACY_AUTOCLAVE_PAGE, title="Autoclave Simulator", visibility="hidden")
        )
    navigation_pages = {
        "": [st.Page("home.py", title="Home", icon="🏠", default=True)],
        "Stable tools": stable_pages,
    }
    if experimental_mode:
        navigation_pages["Experimental"] = experimental_pages

    selected_page = st.navigation(navigation_pages)

    # Create the mode control after navigation so it stays below the menu.
    with st.sidebar:
        st.divider()
        st.toggle(
            "Experimental mode",
            key=EXPERIMENTAL_MODE_WIDGET_KEY,
            on_change=persist_experimental_mode,
            help=(
                "Show developing tools. Experimental models and interfaces may "
                "change and require additional validation."
            ),
        )
        if experimental_mode:
            st.caption("Experimental tools are enabled for this session.")

    st.make_request = make_request
    return selected_page


if __name__ == "__main__":
    render_navigation().run()

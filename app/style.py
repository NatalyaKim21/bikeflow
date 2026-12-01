import streamlit as st

# Shared look and feel. apply_style() is called by every page right after
# set_page_config; caption() replaces st.caption so that the small explanatory
# text under charts and tables stays readable.
_CSS = """
<style>
button[data-baseweb="tab"] p {
    font-size: 1.05rem;
    font-weight: 600;
}
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #D4537E;
}
</style>
"""


def apply_style():
    st.markdown(_CSS, unsafe_allow_html=True)


def caption(text):
    st.markdown(
        f'<p style="color:#6E6D67;font-size:0.9rem;line-height:1.5;'
        f'margin:-0.3rem 0 1rem 0">{text}</p>',
        unsafe_allow_html=True,
    )


def note(text, icon="ℹ️"):
    """A highlighted box for explanations the reader should not miss."""
    st.markdown(
        f'<div style="background:#FBEAF0;border-left:4px solid #D4537E;'
        f'border-radius:6px;padding:0.75rem 1rem;margin:0.5rem 0 1rem 0;'
        f'color:#2C2C2A;line-height:1.5">{icon} {text}</div>',
        unsafe_allow_html=True,
    )

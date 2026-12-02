"""GeneInsight AI — unified Stage 139 entry point."""
import streamlit as st
from application.shared_ui import CSS,NOTICE,brand
from application.workspace import overview,single,batch,xai,performance,history
from application.uat_page import usability

st.set_page_config(page_title='GeneInsight AI',page_icon='🧬',layout='wide',initial_sidebar_state='auto')
st.markdown(CSS,unsafe_allow_html=True)
pg=st.navigation({'Molecular atlas':[
    st.Page(overview,title='Overview',icon=':material/home:',default=True),
    st.Page(single,title='Single variant',icon=':material/biotech:',url_path='single'),
    st.Page(batch,title='Batch analysis',icon=':material/upload_file:',url_path='batch'),
    st.Page(xai,title='Explainable AI',icon=':material/insights:',url_path='explain')],
    'Evidence & research':[
    st.Page(performance,title='Model performance',icon=':material/analytics:',url_path='performance'),
    st.Page(history,title='History & reports',icon=':material/folder_open:',url_path='history'),
    st.Page(usability,title='Usability study',icon=':material/assignment:',url_path='usability')]})
with st.sidebar:
    st.divider(); brand(); st.caption('GRCh38 · CNN + HMM · 201 bp')
    st.caption('Dark by default · Appearance: Streamlit menu → Settings → Theme.')
    st.divider(); st.caption('VIKNESHRAJ D · M.Sc. Data Science\n\nDepartment of Mathematics · SASTRA Deemed University')
    st.caption('Local single-user workspace. No patient data.')
pg.run()
st.divider(); st.caption(NOTICE)

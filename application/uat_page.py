"""Participant questionnaire and local operator analytics; no model calls."""
import uuid
import pandas as pd
import streamlit as st
import plotly.express as px
from application.shared_ui import hero
from application.uat_service import (UATDatabase, TASKS, OUTCOMES, PROFILES, SUS_ITEMS, summarize, export_csv, VERSION)


def reset_participant():
    for key in list(st.session_state):
        if key.startswith('uat_'): del st.session_state[key]


def usability():
    hero('ATLAS 06 / HUMAN FACTORS','Observe the human experience.','An anonymous, optional usability study for GeneInsight AI.')
    st.warning('Local supervised study only. The database is unencrypted and shared across sessions; analytics are not access-controlled. Do not enter names, contact details, patient information or variants. Participation is voluntary.')
    try: db=UATDatabase()
    except Exception as e: st.error(f'Usability database unavailable: {e}'); return
    survey,analytics=st.tabs(['Participant questionnaire','Local researcher analytics'])
    with survey:
        st.caption('Use the same task script for each participant. The observer records outcomes, elapsed time and errors; the participant completes the SUS independently after the tasks.')
        if 'uat_code' not in st.session_state: st.session_state['uat_code']=str(uuid.uuid4())
        if st.session_state.get('uat_submitted'):
            st.success('Response submitted. Keep your withdrawal code privately: '+st.session_state['uat_code'])
            st.button('Start next participant (clear survey fields)',on_click=reset_participant)
        else:
            with st.form('uat_form'):
                consent=st.checkbox('I voluntarily agree to anonymous task observations and questionnaire storage for this academic usability study. I may stop at any time or request deletion using my code.',key='uat_consent')
                profile=st.selectbox('Background (optional)',list(PROFILES),index=len(PROFILES)-1,key='uat_profile')
                st.subheader('1. Observer task record')
                st.caption('For attempted tasks, enter stopwatch seconds and observed errors. Record assisted success separately. For unattempted tasks leave time and errors at zero; they will be stored as missing.')
                tasks={}
                for task,desc in TASKS.items():
                    with st.container(border=True):
                        st.write(f'**{task}** — {desc}')
                        c1,c2,c3=st.columns([2,1,1])
                        outcome=c1.selectbox('Outcome',list(OUTCOMES),index=None,key='uat_outcome_'+task)
                        seconds=c2.number_input('Seconds',min_value=0,max_value=3600,value=0,step=1,key='uat_seconds_'+task)
                        errors=c3.number_input('Errors',min_value=0,max_value=100,value=0,step=1,key='uat_errors_'+task)
                        tasks[task]={'outcome':outcome,'seconds':None if outcome=='Not attempted' and seconds==0 else seconds,'errors':None if outcome=='Not attempted' and errors==0 else errors}
                st.subheader('2. System Usability Scale (SUS)')
                st.caption('Participant: respond to all ten statements independently after using the system. 1 = strongly disagree; 5 = strongly agree. If unsure, choose 3.')
                answers=[]
                for i,item in enumerate(SUS_ITEMS,1):
                    answers.append(st.radio(f'{i}. {item}',[1,2,3,4,5],index=None,horizontal=True,key=f'uat_sus_{i}'))
                comment=st.text_area('Optional suggestions (no identifying or genomic data)',max_chars=500,key='uat_comment')
                submit=st.form_submit_button('Submit anonymous evaluation',type='primary',use_container_width=True)
            if submit:
                try:
                    db.save(st.session_state['uat_code'],consent,profile,answers,tasks,comment)
                    st.session_state['uat_submitted']=True; st.rerun()
                except Exception as e: st.error(str(e))
        st.caption('SUS: Brooke, J. (1996), SUS: A quick and dirty usability scale.')
    with analytics:
        st.subheader('Observed usability results')
        st.caption('Only collected responses are shown; no sample results are inserted. Task completion uses attempted tasks as the denominator.')
        records=db.records(); summary=summarize(records)
        if not records: st.info('No completed usability evaluations yet.')
        else:
            a,b,c,d=st.columns(4); a.metric('Participants',summary['n']); b.metric('Mean SUS',f"{summary['mean_sus']:.1f} / 100"); c.metric('Median SUS',f"{summary['median_sus']:.1f}"); d.metric('SUS sample SD',f"{summary['sd_sus']:.1f}" if summary['sd_sus'] is not None else 'N/A')
            st.caption('SUS is a standardized 0–100 score, not a percentage of users or a measure of clinical accuracy.')
            df=pd.DataFrame(summary['tasks']); chart=df.melt(id_vars='task',value_vars=['unassisted','assisted','failed','not_attempted'],var_name='Outcome',value_name='Count')
            st.plotly_chart(px.bar(chart,x='task',y='Count',color='Outcome',barmode='stack'),use_container_width=True)
            st.dataframe(df,hide_index=True,use_container_width=True,column_config={'completion_rate':st.column_config.NumberColumn(format='%.3f'),'unassisted_rate':st.column_config.NumberColumn(format='%.3f')})
            st.caption('Rates are fractions from 0 to 1. Successful-task time includes assisted and unassisted success. Attempt-time median includes failures. Not-attempted tasks are excluded from rate and time denominators.')
            st.plotly_chart(px.histogram(pd.DataFrame({'SUS':[r['sus'] for r in records]}),x='SUS',range_x=[0,100],nbins=10),use_container_width=True)
            st.download_button('Export task aggregates CSV',export_csv(summary['tasks'],list(summary['tasks'][0])),'uat_task_summary.csv','text/csv')
            st.write('**Optional suggestions**')
            for row in records:
                if row['comment']: st.text(row['comment'])
            with st.expander('Private researcher export / withdrawal'):
                st.warning('Keep participant-level exports local and private. Do not publish them in GitHub.')
                response_rows=[{'code':r['code'],'version':r['version'],'profile':r['profile'],'sus':r['sus'],**{f'q{i}':v for i,v in enumerate(r['answers'],1)},'comment':r['comment']} for r in records]
                task_rows=[{'code':r['code'],'task':k,**v} for r in records for k,v in r['tasks'].items()]
                st.download_button('Private SUS responses CSV',export_csv(response_rows,list(response_rows[0])),'uat_responses_private.csv','text/csv')
                st.download_button('Private task observations CSV',export_csv(task_rows,list(task_rows[0])),'uat_tasks_private.csv','text/csv')
                code=st.text_input('Participant withdrawal code')
                if st.button('Delete matching response',disabled=not code.strip()):
                    if db.delete(code.strip()): st.rerun()
                    else: st.info('No matching code.')
                confirm=st.text_input('Type DELETE UAT to remove all study responses')
                if st.button('Clear study data',disabled=confirm!='DELETE UAT'): db.clear(); st.rerun()
        st.caption(f'Study version: {VERSION}. Small convenience samples are descriptive, not population estimates. Exports and backups are not automatically erased.')

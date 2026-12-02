"""Complete Stage 138 pages; use the Stage 132–137 services unchanged."""
import hashlib
import json
import time
import pandas as pd
import plotly.express as px
import streamlit as st
from application.shared_ui import (ROOT, BASES, CHROMOSOMES, STRATEGIES, NOTICE,
    resources, hero, molecular_atlas, render_sequence, sample_variants, sample_csv, classify_direction, DIRECTION_COLORS, problem)
from application.research_dashboard import load_research, METRICS, PLOTS, PRIMARY, CONTROL, OPT


def navigate(fn):
    paths = {'single':'single','batch':'batch','xai':'explain','performance':'performance','history':'history','usability':'usability'}
    st.switch_page(st.Page(fn,url_path=paths[fn.__name__]))


def overview():
    from application.uat_page import usability
    hero('ATLAS 00 / MOLECULAR OBSERVATORY','Decode the genome.','One nucleotide can change a sequence. Explore how deep learning and probabilistic modelling interpret that variation.')
    molecular_atlas()
    st.subheader('The genome, in numbers')
    a,b,c=st.columns(3)
    a.metric('Verified sequence pairs','1,535,029'); b.metric('Local sequence window','201 bp'); c.metric('Reference assembly','GRCh38')
    st.subheader('Navigate the research atlas')
    pairs=[
        [('01 / Variant lens','Examine one nucleotide substitution against GRCh38.','Single variant',single),('02 / Variant atlas','Screen a collection of SNVs from CSV or VCF.','Batch analysis',batch)],
        [('03 / Molecular signals','Inspect the contributions of DNA context and HMM features.','Explainable AI',xai),('04 / Evidence lab','Compare frozen model results and group-bootstrap intervals.','Model performance',performance)],
        [('05 / Research vault','Save selected analyses and generate documented reports.','History & reports',history),('06 / Human factors','Evaluate the experience using task observations and SUS.','Usability study',usability)]]
    for pair in pairs:
        for col,(heading,description,label,page) in zip(st.columns(2),pair):
            with col:
                with st.container(border=True):
                    st.subheader(heading); st.write(description)
                    if st.button('Open '+label,key='go_'+label,use_container_width=True): navigate(page)
    st.info('Model weights and calibration are frozen. The deployed joint_hybrid model is distinct from the exploratory optimized blend.')


def prediction_summary(pred):
    a,b,c=st.columns(3)
    a.metric('Predicted class',pred['classification']); b.metric('Calibrated score',f"{pred['calibrated_score']:.2%}"); c.metric('Frozen threshold',f"{pred['threshold']:.2%}")
    st.progress(float(pred['calibrated_score']))
    st.caption(f"Raw score: {pred['raw_score']:.6f} · Operating point: {pred['operating_point']} · Score is not personal disease risk.")


def single():
    hero('ATLAS 01 / VARIANT LENS','A single base. A new question.','Locate a substitution on GRCh38 and explore the frozen CNN–HMM prediction.')
    defaults={'single_chr':'17','single_pos':'','single_ref':'A','single_alt':'G'}
    for key,value in defaults.items(): st.session_state.setdefault(key,value)
    if st.button('Load development example'):
        try:
            for key,value in zip(defaults,sample_variants(1)[0]): st.session_state[key]=value
            st.session_state.pop('result',None); st.session_state.pop('xai_result',None)
        except Exception as exc: problem(exc)
    with st.form('single_form'):
        a,b=st.columns(2)
        with a:
            chromosome=st.selectbox('Chromosome',CHROMOSOMES,key='single_chr')
            ref=st.selectbox('Reference (REF)',BASES,key='single_ref')
        with b:
            pos=st.text_input('Genomic position (1-based)',key='single_pos')
            alt=st.selectbox('Alternate (ALT)',BASES,key='single_alt')
        strategy=st.radio('Frozen operating point',list(STRATEGIES))
        confirm=st.checkbox('I confirm this is a public or demonstration GRCh38 variant.')
        submit=st.form_submit_button('Analyze variant',type='primary',use_container_width=True)
    if submit:
        st.session_state.pop('result',None); st.session_state.pop('xai_result',None)
        if not confirm: st.error('Confirm the reference build and research data use first.')
        else:
            try:
                with st.spinner('Verifying frozen model and analyzing variant…'):
                    engine,genome,lock=resources(); start=time.perf_counter()
                    with lock:
                        seq=genome.extract_sequences(chromosome,pos,ref,alt)
                        pred=engine.predict(seq['reference_sequence'],seq['alternate_sequence'],operating_point=STRATEGIES[strategy])
                st.session_state['result']={'sequences':seq,'prediction':pred,'elapsed_seconds':time.perf_counter()-start}
            except Exception as exc: problem(exc)
    result=st.session_state.get('result')
    if not result: return
    seq,pred=result['sequences'],result['prediction']; v=seq['variant']
    st.divider(); st.subheader(f"{v['chromosome']}:{v['position']:,} · {pred['mutation']}")
    st.caption('Last analyzed variant in this session.'); prediction_summary(pred)
    st.caption(f"Analysis time: {result['elapsed_seconds']:.3f} s (resource initialization excluded).")
    with st.expander('DNA sequences',expanded=True):
        st.markdown('**Reference**'); render_sequence(seq['reference_sequence']); st.markdown('**Alternate**'); render_sequence(seq['alternate_sequence']); st.caption('Highlighted base is the mutation at index 100.')
    with st.expander('HMM likelihoods and provenance'):
        hmm=pd.DataFrame.from_dict(pred['hmm_details'],orient='index'); st.dataframe(hmm,use_container_width=True)
        st.bar_chart(hmm['mutation_difference']); st.caption('Likelihood differences are input features, not attributions.')
        st.json({'features':pred['hmm_features'],'model':pred['model'],'model_sha256':pred['model_sha256'],'protocol_sha256':pred['protocol_sha256']})
    st.download_button('Download analysis JSON',json.dumps(result,indent=2,allow_nan=False),'geneinsight_single.json','application/json')
    a,b=st.columns(2)
    if a.button('Explain this prediction',use_container_width=True): navigate(xai)
    if b.button('Save / generate report',use_container_width=True): navigate(history)


def batch():
    from application.batch_service import parse_upload,predict_batch,summarize_results,export_csv,MAX_VARIANTS,MAX_FILE_BYTES
    hero('ATLAS 02 / VARIANT ATLAS','Read variation at scale.','Screen public site-only VCF or CSV records. Each invalid SNV is reported individually.')
    st.caption(f'Up to {MAX_VARIANTS} records · {MAX_FILE_BYTES//1024//1024} MiB · GRCh38 only')
    with st.expander('Input format and sample',expanded=True):
        st.code('chromosome,position,REF,ALT',language='text'); st.caption('VCF must have eight site-level columns; no genotypes, no compressed files. QUAL and FILTER are not used.')
        try: st.download_button('Download development examples',sample_csv(),'sample_variants.csv','text/csv')
        except Exception as exc: st.caption(f'Sample unavailable: {exc}')
    uploaded=st.file_uploader('Upload variants',type=['csv','vcf'])
    strategy=st.radio('Frozen operating point',list(STRATEGIES),key='batch_op')
    confirm=st.checkbox('I confirm GRCh38 and public demonstration data.',key='batch_consent')
    if uploaded is None:
        if st.session_state.get('batch_result'): st.caption('Previous result remains available in History & reports. Upload a file for a new analysis.')
        return
    try: data=uploaded.getvalue(); records=parse_upload(uploaded.name,data)
    except ValueError as exc: st.error(str(exc)); return
    # Never use a previously analyzed batch to display a different upload.
    key=hashlib.sha256(json.dumps([hashlib.sha256(data).hexdigest(),uploaded.name,STRATEGIES[strategy]]).encode()).hexdigest()
    st.write(f'{len(records)} records loaded.'); st.dataframe(pd.DataFrame(records).head(10),hide_index=True,use_container_width=True)
    if st.button('Analyze all variants',type='primary',disabled=not confirm,use_container_width=True):
        st.session_state.pop('batch_result',None); bar=st.progress(0.0); status=st.empty()
        try:
            engine,genome,lock=resources(); start=time.perf_counter()
            def progress(i,n): bar.progress(i/n); status.caption(f'Processed {i}/{n}')
            with lock: results=predict_batch(records,engine,genome,operating_point=STRATEGIES[strategy],progress_callback=progress)
            st.session_state['batch_result']={'input_key':key,'filename':uploaded.name,'results':results,'elapsed':time.perf_counter()-start}
            status.success('Analysis completed.')
        except Exception as exc: bar.empty(); problem(exc)
    saved=st.session_state.get('batch_result')
    if not saved or saved['input_key']!=key or not confirm: return
    results=saved['results']; summary=summarize_results(results); df=pd.DataFrame(results)
    st.divider(); st.subheader('Batch results')
    for col,(name,value) in zip(st.columns(4),[(n,summary[k]) for n,k in [('Total','total'),('Pathogenic','pathogenic'),('Benign','benign'),('Rejected','rejected')]]): col.metric(name,value)
    st.caption(f"Processing time: {saved['elapsed']:.3f} s")
    counts=pd.DataFrame({'Class':['Benign','Pathogenic','Rejected'],'Count':[summary['benign'],summary['pathogenic'],summary['rejected']]})
    st.plotly_chart(px.pie(counts,names='Class',values='Count',hole=.65),use_container_width=True)
    good=df[df.status=='Success'].copy()
    if not good.empty:
        good['calibrated_score']=pd.to_numeric(good.calibrated_score); st.plotly_chart(px.histogram(good,x='calibrated_score',color='classification',range_x=[0,1],nbins=20),use_container_width=True)
    sel=st.selectbox('Filter',['All','Benign','Pathogenic','Rejected'])
    filtered=df if sel=='All' else df[df.status=='Rejected'] if sel=='Rejected' else df[df.classification==sel]
    st.dataframe(filtered[['source_row','chromosome','position','REF','ALT','status','classification','calibrated_score','threshold','error']],hide_index=True,use_container_width=True)
    a,b=st.columns(2); a.download_button('Complete CSV',export_csv(results),'geneinsight_batch.csv','text/csv'); b.download_button('Filtered CSV',export_csv(filtered.to_dict('records')),'geneinsight_filtered.csv','text/csv')
    if st.button('Save / generate report',use_container_width=True): navigate(history)


def xai():
    from application.explainability import explain_variant
    from application.history import prediction_identity
    hero('ATLAS 03 / MOLECULAR SIGNALS','Follow the signal.','Inspect three conditional Integrated Gradients contrasts of the frozen joint_hybrid logit.')
    source=st.session_state.get('result')
    if not source:
        st.info('Analyze a single variant first.')
        if st.button('Open single analysis'): navigate(single)
        return
    seq,pred=source['sequences'],source['prediction']; v=seq['variant']; st.subheader(f"{v['chromosome']}:{v['position']:,} · {pred['mutation']}"); prediction_summary(pred)
    key=prediction_identity(source)
    if st.button('Explain this prediction',type='primary',use_container_width=True):
        st.session_state.pop('xai_result',None)
        try:
            engine,_,lock=resources(); start=time.perf_counter()
            with st.spinner('Calculating attributions…'):
                with lock: explanation=explain_variant(engine,seq['reference_sequence'],seq['alternate_sequence'],expected_prediction=pred)
            st.session_state['xai_result']={'input_key':key,'explanation':explanation,'elapsed':time.perf_counter()-start}
        except Exception as exc: problem(exc)
    saved=st.session_state.get('xai_result')
    if not saved or saved['input_key']!=key: return
    e=saved['explanation']; positions=pd.DataFrame(e['position_attributions']); hmm=pd.DataFrame(e['hmm_attributions']); channels=pd.DataFrame(e['mutation_channels'])
    if e['completeness_ok']: st.success('All three numerical completeness checks passed.')
    else: st.warning('At least one completeness check failed after retry; interpret affected attributions cautiously.')
    st.caption(f"Calculation time: {saved['elapsed']:.3f} s")
    a,b,c,d=st.tabs(['DNA importance','HMM features','Mutation channels','Verification'])
    with a:
        mode=st.radio('Contrast',['Context','Mutation'],horizontal=True).lower(); kind=st.radio('Display',['Signed','Absolute'],horizontal=True).lower(); radius=st.select_slider('Window radius',options=[10,25,50,100],value=100)
        col=f'{mode}_{kind}_ig'; sub=positions[positions.relative_position.between(-radius,radius)].copy()
        sub['Direction']=sub[col].map(classify_direction) if kind=='signed' else 'Magnitude'
        fig=px.bar(sub,x='relative_position',y=col,color='Direction',color_discrete_map={**DIRECTION_COLORS,'Magnitude':'#8264c9'},hover_data=['reference_base','alternate_base'],labels={'relative_position':'Position relative to SNV',col:'Logit attribution'}); fig.add_vline(x=0,line_dash='dash'); st.plotly_chart(fig,use_container_width=True)
        st.caption('Mutation contrast: REF/REF baseline, zero flanks by construction. Context contrast: uniform flanks, centre unchanged. HMM fixed for both.')
        if not e['diagnostics'][mode]['passed']: st.warning('Numerical completeness not met for this contrast.')
        rank=f'{mode}_absolute_ig'; st.dataframe(positions[positions[rank]>1e-8].nlargest(10,rank),hide_index=True,use_container_width=True)
        st.download_button('DNA attribution CSV',positions.to_csv(index=False),'dna_attributions.csv','text/csv')
    with b:
        frame=hmm.assign(Direction=hmm.logit_attribution.map(classify_direction)); fig=px.bar(frame,x='logit_attribution',y='feature',color='Direction',orientation='h',color_discrete_map=DIRECTION_COLORS,hover_data=['feature_value','baseline_value']); fig.add_vline(x=0); st.plotly_chart(fig,use_container_width=True)
        st.caption('Training-pool mean baseline; fixed CNN embedding. Positive/negative values affect the raw pathogenic-class logit.')
        if not e['diagnostics']['hmm']['passed']: st.warning('HMM completeness check failed.')
        st.dataframe(hmm,hide_index=True,use_container_width=True); st.download_button('HMM attribution CSV',hmm.to_csv(index=False),'hmm_attributions.csv','text/csv')
    with c:
        st.plotly_chart(px.bar(channels.assign(Direction=channels.mutation_attribution.map(classify_direction)),x='channel',y='mutation_attribution',color='Direction',color_discrete_map=DIRECTION_COLORS),use_container_width=True)
        if not e['diagnostics']['mutation']['passed']: st.warning('Mutation completeness check failed.')
        st.dataframe(channels,hide_index=True,use_container_width=True)
    with d:
        st.dataframe(pd.DataFrame.from_dict(e['diagnostics'],orient='index'),use_container_width=True); st.caption('Completeness checks numerical approximation, not clinical validity. Separate contrasts must not be added.')
        st.json({'original_logit':e['original_logit'],'model_sha256':pred['model_sha256'],'protocol_sha256':pred['protocol_sha256']})
    st.download_button('Complete explanation JSON',json.dumps({'variant':v,'genome_build':'GRCh38',**e},indent=2,allow_nan=False),'geneinsight_xai.json','application/json')
    if st.button('Save explanation / PDF'): navigate(history)
    if st.button('Clear explanation'): st.session_state.pop('xai_result',None); st.rerun()


def performance():
    hero('ATLAS 04 / EVIDENCE LAB','Measure what the model learned.','Review original Stage 11 held-out reports without reopening the test dataset.')
    try: report=load_research(ROOT)
    except Exception as exc:
        st.error(f'Stage 11 report unavailable or inconsistent: {exc}'); st.caption('No fabricated metrics or replacement results. Restore the original reports.'); return
    df=report['metrics']; op=st.radio('Frozen operating point',['max_f1','recall_target'],horizontal=True,format_func=lambda s:'Maximum F1 (development)' if s=='max_f1' else 'Recall-prioritized (development)'); table=df[df.operating_point==op].copy(); deployed=table[table.model==PRIMARY].iloc[0]
    for col,(n,v) in zip(st.columns(4),[('Deployed AP',deployed.average_precision),('ROC-AUC',deployed.roc_auc),('F1',deployed.f1),('Brier score',deployed.brier_calibrated)]): col.metric(n,f'{v:.4f}')
    st.caption('AP and ROC-AUC use raw ranking scores. Threshold metrics and calibrated Brier score use frozen calibration. The held-out recall need not meet the development recall target.')
    st.subheader('Model comparison · 14 configurations'); metric=st.selectbox('Metric',list(METRICS),format_func=METRICS.get); selected=st.multiselect('Models to compare',table.model.tolist(),default=table.model.tolist()); view=table[table.model.isin(selected)].copy()
    if not view.empty:
        view['Role']=view.model.map(lambda m:'Deployed hybrid' if m==PRIMARY else 'Matched control' if m==CONTROL else 'Exploratory blend' if m==OPT else 'Research baseline'); sorted_view=view.sort_values(metric,ascending=metric.startswith('brier'))
        st.plotly_chart(px.bar(sorted_view,x=metric,y='model',color='Role',orientation='h',labels={metric:METRICS[metric]},height=max(380,34*len(view))),use_container_width=True)
        st.dataframe(view[['model','training_rows','threshold',*METRICS]],hide_index=True,use_container_width=True)
    else: st.info('Select at least one model.')
    st.caption('Stage 7 models used the full training split; later models used matched fitting pools. Comparison is descriptive; no deployment model is selected using held-out results.')
    g=report['gain']; st.subheader('Prespecified HMM ablation'); st.metric('Hybrid − matched CNN AP (percentage points)',f"{100*g['estimate']:+.4f}"); st.write(f"95% paired group-bootstrap interval: [{100*g['ci_low']:+.4f}, {100*g['ci_high']:+.4f}] pp")
    st.caption('Interval includes zero: no clear evidence of a difference.' if g['ci_low']<=0<=g['ci_high'] else 'Interval excludes zero in '+('positive' if g['ci_low']>0 else 'negative')+' direction. Conditional on trained models and group assumptions.')
    st.dataframe(report['intervals'],hide_index=True,use_container_width=True)
    st.subheader('Saved evaluation figures')
    for name,label in PLOTS.items():
        with st.expander(label,expanded=name in ('roc.png','pr.png')):
            path=report['folder']/name
            if path.is_file(): st.image(str(path),use_container_width=True)
            else: st.caption('Original image file unavailable.')
    with st.expander('Frozen protocol & source report'):
        st.code(report['sha256']); st.text(report['report']); st.json({'blend_weight':report['protocol']['blend_weight'],'thresholds':report['protocol']['thresholds'][PRIMARY]})
    st.download_button('Original evaluation metrics CSV',(report['folder']/'all_test_metrics.csv').read_bytes(),'all_test_metrics.csv','text/csv')


def history():
    from application.history import HistoryDatabase,matching_explanation
    from application.report_generator import generate_pdf,variant_name
    from application.batch_service import summarize_results,export_csv
    hero('ATLAS 05 / RESEARCH VAULT','Preserve the evidence.','Save selected public variant results, review previous analyses and export reports.')
    st.warning('Local single-user database; unencrypted and shared across sessions. Do not upload or store private patient data.')
    try: db=HistoryDatabase()
    except Exception as exc: problem(exc); return
    s=st.session_state.get('result'); b=st.session_state.get('batch_result'); e=st.session_state.get('xai_result'); choices={}
    if s:
        title=variant_name(s['sequences']['variant']); p=s['prediction']; choices['Single']=('Single',title,f"{p['classification']} | {p['calibrated_score']:.2%}",{'single':s})
        if matching_explanation(s,e): choices['XAI']=('XAI',title,'Integrated Gradients',{'single':s,'explanation':e['explanation'],'xai_elapsed_seconds':e['elapsed']})
    if b:
        counts=summarize_results(b['results']); choices['Batch']=('Batch',b['filename'],f"{counts['total']} records | {counts['rejected']} rejected",{'batch':b})
    with st.container(border=True):
        st.subheader('Save current session analysis')
        if choices:
            choice=st.selectbox('Analysis',list(choices)); kind,title,summary,payload=choices[choice]; st.write(title); st.caption(summary)
            confirm=st.checkbox('I consent to storing this selected public demonstration analysis locally.',key='save_consent_'+hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()[:20])
            if st.button('Save analysis',disabled=not confirm,type='primary'):
                try:
                    rid,added=db.save(kind,title,summary,payload); st.success(('Saved: ' if added else 'Already saved: ')+rid)
                except Exception as exc: problem(exc)
        else: st.caption('No current analysis; run single or batch analysis first.')
    counts=db.statistics()
    for col,(n,k) in zip(st.columns(4),[('Saved','total'),('Single','Single'),('Batch','Batch'),('XAI','XAI')]): col.metric(n,counts[k])
    a,b=st.columns([2,1]); search=a.text_input('Search archive'); kind=b.selectbox('Type',['All','Single','Batch','XAI']); records=db.list_records(search,kind)
    if records:
        lookup={r['id']:r for r in records}; st.dataframe(pd.DataFrame(records),hide_index=True,use_container_width=True)
        rid=st.selectbox('Saved record',list(lookup),format_func=lambda k:lookup[k]['title']+' | '+lookup[k]['kind']+' | '+k); record=db.get_record(rid)
        if record is None: st.warning('Record was deleted.'); return
        payload=record['payload']; st.subheader(record['title']); st.caption(record['created_at']+' UTC')
        if record['kind'] in ('Single','XAI'):
            prediction_summary(payload['single']['prediction']); st.dataframe(pd.DataFrame([payload['single']['prediction']['hmm_features']]),hide_index=True,use_container_width=True)
            if record['kind']=='XAI':
                exp=payload['explanation']; dna=pd.DataFrame(exp['position_attributions']); hmm=pd.DataFrame(exp['hmm_attributions'])
                if not exp['completeness_ok']: st.warning('One or more completeness checks failed.')
                st.bar_chart(dna.set_index('relative_position')['context_signed_ig']); st.dataframe(hmm,hide_index=True,use_container_width=True); st.download_button('Saved DNA CSV',dna.to_csv(index=False),'saved_dna.csv','text/csv'); st.download_button('Saved HMM CSV',hmm.to_csv(index=False),'saved_hmm.csv','text/csv')
        else:
            st.dataframe(pd.DataFrame(payload['batch']['results']),hide_index=True,use_container_width=True); st.download_button('Saved batch CSV',export_csv(payload['batch']['results']),'saved_batch.csv','text/csv')
        if st.button('Generate PDF report'):
            st.session_state.pop('history_pdf',None)
            try: st.session_state['history_pdf']={'record_id':rid,'content':generate_pdf(record)}
            except Exception as exc: problem(exc)
        pdf=st.session_state.get('history_pdf')
        if pdf and pdf['record_id']==rid: st.download_button('Download PDF',pdf['content'],f'{rid}.pdf','application/pdf')
        st.download_button('Complete record JSON',json.dumps(record,indent=2,allow_nan=False),f'{rid}.json','application/json')
        with st.expander('Delete selected record'):
            yes=st.checkbox('Confirm deletion',key='delete_'+rid)
            if st.button('Delete record',disabled=not yes): db.delete(rid); st.session_state.pop('history_pdf',None); st.rerun()
    else: st.info('No saved records match.')
    with st.expander('Clear all history'):
        st.caption('Deletes database entries only; downloads and backups are unaffected.')
        confirm=st.text_input('Type DELETE ALL')
        if st.button('Clear saved records',disabled=confirm!='DELETE ALL'): db.clear(); st.session_state.pop('history_pdf',None); st.rerun()

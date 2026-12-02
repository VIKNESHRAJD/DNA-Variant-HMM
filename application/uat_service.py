"""Local, anonymous usability study. Separate from prediction history."""
import csv
import io
import json
import math
import sqlite3
import statistics
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'artifacts/stage13/usability.sqlite3'
VERSION = 'stage139-v1'
# Standard System Usability Scale (Brooke, 1996), freely usable with acknowledgement.
SUS_ITEMS = (
    'I think that I would like to use this system frequently.',
    'I found the system unnecessarily complex.',
    'I thought the system was easy to use.',
    'I think that I would need the support of a technical person to be able to use this system.',
    'I found the various functions in this system were well integrated.',
    'I thought there was too much inconsistency in this system.',
    'I would imagine that most people would learn to use this system very quickly.',
    'I found the system very cumbersome to use.',
    'I felt very confident using the system.',
    'I needed to learn a lot of things before I could get going with this system.'
)
TASKS = {
    'T1': 'Load a public development example and produce a single-variant prediction.',
    'T2': 'Make REF and ALT identical and recognize the validation error.',
    'T3': 'Identify the predicted class, calibrated score and frozen threshold; explain why the score is not personal disease risk.',
    'T4': 'Download the development examples, upload the CSV and run batch analysis.',
    'T5': 'Explain a single prediction and identify the strongest HMM attribution and its direction.',
    'T6': 'Find the held-out AP and ROC-AUC for the deployed hybrid on Model performance.',
    'T7': 'Save a public example with consent and download its PDF report.',
    'T8': 'Switch the appearance theme using the Streamlit settings menu.'
}
OUTCOMES = ('Unassisted success','Assisted success','Failed','Not attempted')
PROFILES = ('Data science / computing','Life sciences / biotechnology','Faculty / researcher','Other','Prefer not to say')


def sus_score(answers):
    if len(answers) != 10 or any(type(v) is not int or not 1 <= v <= 5 for v in answers):
        raise ValueError('All ten SUS items require an integer response from 1 to 5.')
    return 2.5 * sum(v-1 if i%2==0 else 5-v for i,v in enumerate(answers))


def validate_tasks(tasks):
    if set(tasks) != set(TASKS): raise ValueError('Record exactly one outcome for every study task.')
    clean={}
    for k in TASKS:
        t=tasks[k]; outcome=t['outcome']; seconds=t['seconds']; errors=t['errors']
        if outcome not in OUTCOMES: raise ValueError(f'{k}: select an outcome.')
        if outcome=='Not attempted':
            if seconds is not None or errors is not None: raise ValueError(f'{k}: unattempted tasks have no timing or errors.')
        else:
            if isinstance(seconds,bool) or not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or not 0<seconds<=3600:
                raise ValueError(f'{k}: enter observed elapsed seconds (1–3600).')
            if type(errors) is not int or not 0<=errors<=100:
                raise ValueError(f'{k}: enter observed errors (0–100).')
        clean[k]={'outcome':outcome,'seconds':seconds,'errors':errors}
    return clean


class UATDatabase:
    def __init__(self,path=DB):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as c:
            c.execute('''CREATE TABLE IF NOT EXISTS uat_responses (
                code TEXT PRIMARY KEY, version TEXT NOT NULL, submitted_at TEXT NOT NULL,
                profile TEXT NOT NULL, answers TEXT NOT NULL, tasks TEXT NOT NULL, comment TEXT NOT NULL)''')

    @contextmanager
    def connect(self):
        c=sqlite3.connect(self.path,timeout=10); c.row_factory=sqlite3.Row
        try:
            c.execute('PRAGMA secure_delete=ON'); yield c; c.commit()
        except Exception:
            c.rollback(); raise
        finally: c.close()

    def save(self,code,consent,profile,answers,tasks,comment=''):
        if consent is not True: raise ValueError('Consent is required.')
        if str(UUID(code))!=code: raise ValueError('Invalid participant code.')
        if profile not in PROFILES: raise ValueError('Invalid participant category.')
        sus_score(answers); tasks=validate_tasks(tasks)
        if not isinstance(comment,str) or len(comment)>500: raise ValueError('Comment limit: 500 characters.')
        # No names, email, variant, sequences, IP or patient records are requested or stored.
        with self.connect() as c:
            result=c.execute('INSERT INTO uat_responses VALUES (?,?,?,?,?,?,?) ON CONFLICT(code) DO NOTHING',
                (code,VERSION,datetime.now(timezone.utc).isoformat(timespec='seconds'),profile,json.dumps(answers),json.dumps(tasks),comment.strip()))
            return result.rowcount==1

    def records(self):
        with self.connect() as c: rows=c.execute('SELECT * FROM uat_responses WHERE version=? ORDER BY submitted_at,code',(VERSION,)).fetchall()
        result=[]
        for row in rows:
            r=dict(row); r['answers']=json.loads(r['answers']); r['tasks']=json.loads(r['tasks']); r['sus']=sus_score(r['answers']); result.append(r)
        return result

    def delete(self,code):
        with self.connect() as c: return c.execute('DELETE FROM uat_responses WHERE code=? AND version=?',(code,VERSION)).rowcount==1

    def clear(self):
        with self.connect() as c: return c.execute('DELETE FROM uat_responses WHERE version=?',(VERSION,)).rowcount


def summarize(records):
    scores=[sus_score(r['answers']) for r in records]
    by_task=[]
    for task in TASKS:
        entries=[r['tasks'][task] for r in records]; attempted=[v for v in entries if v['outcome']!='Not attempted']
        n=len(attempted); u=sum(v['outcome']=='Unassisted success' for v in attempted); a=sum(v['outcome']=='Assisted success' for v in attempted)
        success=[v['seconds'] for v in attempted if v['outcome'] in OUTCOMES[:2]]
        by_task.append(dict(task=task,description=TASKS[task],attempted=n,unassisted=u,assisted=a,failed=n-u-a,not_attempted=len(entries)-n,
            completion_rate=(u+a)/n if n else None,unassisted_rate=u/n if n else None,
            median_success_seconds=statistics.median(success) if success else None,
            median_attempt_seconds=statistics.median(v['seconds'] for v in attempted) if n else None,
            errors=sum(v['errors'] for v in attempted)))
    return dict(n=len(scores),mean_sus=statistics.mean(scores) if scores else None,
        median_sus=statistics.median(scores) if scores else None,
        sd_sus=statistics.stdev(scores) if len(scores)>1 else None,tasks=by_task)


def export_csv(rows,columns):
    def safe(v):
        if isinstance(v,str) and (v.lstrip().startswith(('=','+','-','@')) or v.startswith(('\t','\r','\n'))): return "'"+v
        return v
    buf=io.StringIO(newline=''); writer=csv.DictWriter(buf,fieldnames=columns); writer.writeheader()
    for r in rows: writer.writerow({c:safe(r.get(c,'')) for c in columns})
    return buf.getvalue().encode('utf-8-sig')

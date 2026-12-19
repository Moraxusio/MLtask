"""Extract only item, timestamp and user. Do not record grades or profiles."""
from pathlib import Path
import polars as pl
import orjson, sys, zipfile, shutil, json, hashlib
p=Path("data")
def extract(ds):
    z=zipfile.ZipFile(p/f'{ds}.zip')
    name='user_video_act.json' if ds=='mooc' else 'Log_Problem.csv'
    file,=[f for f in z.namelist() if f.split('/')[-1]==name]
    if ds=='mooc':
        frames=[]
        def flush(rows):
            frames.append(pl.DataFrame(rows,orient='row',schema=['u','i','time']))
            rows.clear()
        rows=[]
        for line in z.open(file):
            rec=orjson.loads(line)
            rows.extend((rec['id'],e['video_id'],e['local_start_time']) for e in rec['activity'])
            if len(rows)>=150000: flush(rows)
        if rows: flush(rows)
        df=pl.concat(frames)
    else:
        tmp=p/'Log_Problem.tmp'
        try:
            with z.open(file) as f, tmp.open('wb') as out:
                shutil.copyfileobj(f,out,2**20)
            df=pl.read_csv(tmp,columns=['timestamp_TW','uuid','ucid'],infer_schema=False).rename(
                {'timestamp_TW':'time','uuid':'u','ucid':'i'})
        finally: tmp.unlink(missing_ok=True)
    raw=len(df)
    df=df.select('u','i',pl.col('time').str.slice(0,19).str.strptime(pl.Datetime,'%Y-%m-%d %H:%M:%S',strict=False).dt.epoch('s').alias('t'))
    if ds=='mooc':
        df.filter(pl.col('t')<1420070400).write_parquet(p/'pre2015.parquet')
        df=df.filter(pl.col('t')>=1420070400)
    if ds=='junyi': assert df['t'].null_count()==0 and (df['t']%900==0).all()
    first=df.group_by('u','i').agg(pl.col('t').min()).sort('u','t','i')
    out=dict(dataset=ds,archive_file=file,raw=raw,removed=raw-len(df),first=len(first),users=first['u'].n_unique(),items=first['i'].n_unique(),tmin=first['t'].min(),tmax=first['t'].max())
    print(out,flush=True)
    first.write_parquet(p/f'{ds}.parquet')
    Path(f'results/{ds}_input.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    extract(sys.argv[1])

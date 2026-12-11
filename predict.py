import argparse,json
from pathlib import Path
from stage1.preprocess import read_image
from stage3.predict import load_task,analyze
from config import CLASSES

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--models',default='models');p.add_argument('--out',default='outputs/prediction.json');a=p.parse_args()
    models={task:load_task(task,Path(a.models)/f'{task}.keras') for task in CLASSES}
    result=analyze(read_image(a.image),models);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

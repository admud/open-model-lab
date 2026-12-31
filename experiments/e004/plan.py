"""Which clips to render. The four 'seen' test pairs are left out on purpose, and no clip uses a
place or action from the 'new' tests."""
import json
from make_prompts import WHO,STYLE
MOVES={'wave':'waves hello','walk':'walks forward','run':'runs forward','jump':'jumps with joy','dance':'dances','spin':'spins around','bow':'bows politely','cheer':'cheers with both arms up','look':'looks around','point':'points to the side','laugh':'laughs'}
PLACES=['park','beach','flower meadow','cosy bedroom','classroom','theatre stage']
SHOTS={'full':'Full body shot.','medium':'Medium shot from the waist up.','close':'Close-up of her face.','side':'Side view, full body.','high':'Slightly high angle full body shot.'}
OUT={('bibi','wave','park'),('bibi','jump','beach'),('rubi','dance','cosy bedroom'),('rubi','walk','park')}
def make():
    P={}
    for w,off in(('bibi',0),('rubi',3)):
        n=0
        for r in range(3):
            for i,m in enumerate(MOVES):
                pl=PLACES[(i*(r+1)+r*2+off)%6]
                if m in('walk','run') and pl in('cosy bedroom','classroom'): pl=['beach','flower meadow','theatre stage'][r]
                while (w,m,pl) in OUT: pl=PLACES[(PLACES.index(pl)+1)%3]
                if m in('look','laugh'): s=['close','medium','close'][r]
                elif m in('wave','bow','cheer','point'): s=['full','medium','high'][r]
                elif m in('walk','run'): s=['full','side','high'][r]
                else: s=['full','full','high'][r]
                if s=='side' and pl=='park': pl='beach'   # a tree blocks the side camera there
                if r==2 and i%11 in(6,9): continue
                P[f'{w}-{n:02d}']=(w,m,pl,s,[0,18,-22,35,-12][(i+r)%5] if s!='side' else 0); n+=1
    return P
PLAN=make()
AN={'beach':'on a beach','park':'in a sunny park','flower meadow':'in a flower meadow','cosy bedroom':'in a cosy bedroom','classroom':'in a classroom','theatre stage':'on a theatre stage'}
def caption(c): w,m,pl,s,_=PLAN[c]; return f"{WHO[w]}, {MOVES[m]} {AN[pl]}. {SHOTS[s]} {STYLE}"
if __name__=='__main__':
    assert not any((w,m,p) in OUT for w,m,p,_,_ in PLAN.values())
    json.dump({c:caption(c) for c in PLAN}|{'empty':''},open('captions.json','w'),indent=1); print(len(PLAN)); import collections; print(collections.Counter(p[2] for p in PLAN.values())); print(caption('bibi-03'))

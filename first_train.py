"""Replay the seed-172 sampled states for every optimization seed."""
import sys
from pathlib import Path
import train4, memory4
from data4 import restore, train_rows
from workshop.replay_rows import visit_pool

def run(arm, seed):
    assert arm in ('B','D') and seed in (172,172002,172003,172004)
    def replay(_, epoch, pool):
        log, *_ = visit_pool(arm, epoch)
        return train_rows(172,epoch,[restore(r['s']) for r in log])
    train4.train_rows = replay
    train4.init = memory4.init
    train4.run(arm,seed,Path('out/first')/f'{arm}_{seed}')

if __name__ == '__main__':
    run(sys.argv[1],int(sys.argv[2]))

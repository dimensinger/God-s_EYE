"""Permutation of the existing task set: balance angles before a budget cutoff."""
from contextlib import contextmanager
from . import mixed_initializers as original
from .geometry_adapter import correspondence_templates

def tasks(selected):
    banks={kind:correspondence_templates(kind) for kind,_,_ in selected}
    counts={kind:len(bank)*(1 if kind=='C3' else len(original.GRID)) for kind,bank in banks.items()}
    for kind,bank in banks.items():
        if kind!='C3' and len(bank)%len(original.GRID):
            raise ValueError('The verified cyclic order requires a grid-divisible template count')
    for step in range(max(counts.values(),default=0)):
        for index,(kind,ids,xy) in enumerate(selected):
            if step>=counts[kind]: continue
            bank=banks[kind];template=bank[(step+index*7)%len(bank)]
            if kind=='C3': angle=0.
            else:
                phase=(step+step//len(bank)+index)%len(original.GRID)
                angle=float(original.GRID[phase])
            yield kind,ids,xy,template,angle

@contextmanager
def balanced_order():
    previous=original.tasks
    original.tasks=tasks
    try: yield
    finally: original.tasks=previous

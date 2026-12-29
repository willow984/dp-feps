"""Minimal local contract needed by the copied contribution-1 mechanism."""
import csv
from settings import ROOT
B,C,N=64,.5,1024
LOCKED=ROOT/'vendor/manifests'
def read_csv(path):
    with open(path) as f: return list(csv.DictReader(f))

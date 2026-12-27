"""Export the exact supplementary text, source and profile rule for each library entry."""
import argparse
import csv
from pathlib import Path
from fusion_history import route_and_text
from knowledge import ITEMS


def export(path):
    routes, rules = route_and_text(ITEMS)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=['id','condition','source','text','route','rule','prompt_suffix'])
        writer.writeheader()
        for item, route, rule in zip(ITEMS, routes, rules):
            writer.writerow(dict(**item, route=int(route), rule=rule,
                                 prompt_suffix='\nPV mechanism: '+item['text']+' '+rule))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('analysis/knowledge_profiles.csv'))
    export(parser.parse_args().out)

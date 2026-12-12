"""Exercise the imported response quality metrics on known token counts and text."""
import __future__
import ast
import csv
import json
from pathlib import Path
import re
import statistics
from tempfile import TemporaryDirectory
from typing import Any

source=Path(__file__).resolve().parents[1]/'src/count_only_reference/isolated_evaluator.py'
# Only load the unmodified CPU functions. Importing the module also loads GPU model libraries.
tree=ast.parse(source.read_text())
names={'quality','read_jsonl','write_csv','repeated_ngram'}
nodes=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in names)
       or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MARKER_RE' for t in n.targets))]
env=dict(re=re,csv=csv,json=json,Path=Path,statistics=statistics,Any=Any)
# Preserve the evaluator's postponed annotations when compiling its extracted functions.
code = compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec',
               flags=__future__.annotations.compiler_flag, dont_inherit=True)
exec(code, env)
fixtures=[
  ('plain_comparison','Five is greater than two: 5 > 2.',12,0,0,0,0,0),
  ('role_prefix','Assistant: Here is the answer.',8,1,0,0,0,0),
  ('role_delimiter','<|assistant|> Here is the answer.',8,1,0,0,0,0),
  ('empty','',0,0,1,1,0,0),
  ('near_cap_repetition',' '.join(['one two three four']*60),250,0,0,0,1,1),
]
# Run every diagnostic on every case below.
for name,text,marker in (
    ('chained_inequality','2 < 5 > 3 and x >= y.',0),
    ('comparison_at_start','> 2 is the constraint.',0),
    ('ordinary_role_noun','The assistant helped the user solve the problem.',0),
    ('inline_role_with_colon','They asked the assistant: could you explain?',0),
    ('longer_word','Assistantship: funding begins in September.',0),
    ('bare_role_word','Assistant',0),
    ('indented_role','  sYsTeM: answer briefly.',1),
    ('new_line_role','One line.\nHuman: follow-up',1),
    ('bot_prefix','Bot: hello',1),
    ('user_prefix','User: hello',1),
    ('embedded_delimiter','Next turn <|user|> hello',1),
    ('malformed_delimiter','An incomplete <|assistant> delimiter.',0),
):
    fixtures.append((name,text,12,marker,0,0,0,0))
fields=('marker_artifact_rate','empty_rate','very_short_rate','near_cap_rate','repeated_ngram_rate')
result=[]
with TemporaryDirectory() as tmp:
    env['PKG']=Path(tmp)
    for name,text,n,*expected in fixtures:
        p=Path(tmp)/'fixture.jsonl'
        p.write_text(json.dumps(dict(generated=text,generated_new_tokens=n))+'\n')
        row=env['quality']([dict(seed=42,method='fixture',run_id=name,generation_jsonl=str(p))])[0]
        for key,value in zip(fields,expected):
            result.append(dict(fixture=name,metric=key,expected=value,observed=row[key],passed=row[key]==value))
out=Path(__file__).with_name('quality_unit_results.json')
out.write_text(json.dumps(result,indent=2)+'\n')
fail=[r for r in result if not r['passed']]
print(f'{len(result)-len(fail)}/{len(result)} fixture checks passed')
for r in fail: print(r)
raise SystemExit(bool(fail))

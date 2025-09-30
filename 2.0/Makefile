.PHONY: venv install seed-all feed-watch feed-index stream serve

venv:
\tpython -m venv .venv

install:
\t. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

seed-all:
\tpython -m bootstrap.cli normalize --conf conf/bootstrap.yaml
\tpython -m bootstrap.cli frames    --conf conf/bootstrap.yaml
\tpython -m bootstrap.cli sections  --conf conf/bootstrap.yaml
\tpython -m bootstrap.cli motifs    --conf conf/bootstrap.yaml
\tpython -m bootstrap.cli train-form   --conf conf/bootstrap.yaml
\tpython -m bootstrap.cli train-timbre --conf conf/bootstrap.yaml
\tpython -m bootstrap.cli export --conf conf/bootstrap.yaml --version v001 --out artifacts/seed

feed-watch:
\tpython -m runtime.cli ingest-watch --conf conf/runtime.yaml

feed-index:
\tpython -m runtime.cli build-index --conf conf/runtime.yaml

stream:
\tARTIFACTS=artifacts/seed python -m runtime.cli stream --conf conf/runtime.yaml

serve:
\tpython -m http.server 8080

import os
from fixed_common import judge
from responses_client import Client


def configure(core):
    client = Client({"base_url": os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:18080/v1")})
    core.api = client
    original_start = core.start_container

    def start(q, components, trial):
        name = original_start(q, components, trial)
        # Use only selected, read-only mounted scripts. No unselected task skill paths.
        script = "import pathlib,site; p=pathlib.Path(site.getsitepackages()[0])/'agentrec_selected_skills.pth'; p.write_text('\\n'.join(str(x) for x in sorted(pathlib.Path('/skills').glob('*/scripts')))+'\\n')"
        core.require(["docker", "exec", name, "python", "-c", script])
        return name

    core.start_container = start

    def score(record):
        trial = core.ROOT / "trials" / f"{record['sample_id']}__r{record['recommendation_rank']:02d}"
        return judge(client, record, trial)

    core.judge = score

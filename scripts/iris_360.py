# Iris 360 support for Forge Neo
# Entry point: Forge Neo imports every scripts/*.py at startup, before the UI and before any model loads, which is
# when the model gets registered. Everything runs in the module scope; any failure leaves Forge Neo unchanged and
# says so in the console.

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False

try:
    from forge_iris360.native import compat

    _problems = compat.check()
    if _problems:
        compat.report(_problems)
    else:
        from forge_iris360.native import patches

        patches.apply()
        ENABLED = True
except Exception:
    print("[Iris 360] failed to enable, the WebUI is unchanged:")
    traceback.print_exc()

if ENABLED:
    from modules import script_callbacks, scripts

    from forge_iris360 import script as iris360

    # on every load of the script, since a UI reload clears the callbacks
    script_callbacks.on_before_image_saved(iris360.before_image_saved)
    try:
        from forge_iris360.native import presets

        presets.hook()
    except Exception as e:
        print(f"[Iris 360] could not add its UI preset: {e}")

    class Iris360Script(scripts.Script):
        sorting_priority = 10
        create_group = False

        def title(self):
            return "Iris 360"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            if is_img2img:
                return []
            import gradio as gr

            with gr.Accordion("Iris 360", open=False):
                people = gr.Checkbox(False, label="Allow people", elem_id="iris_360_people")
                raw = gr.Checkbox(False, label="Raw prompt", elem_id="iris_360_raw")
                gr.Markdown("Only for the Iris 360 model. The prompt is wrapped in the text the model expects, which "
                            "also says that nobody is in the scene.\n\n"
                            "**Allow people** leaves that sentence out. **Raw prompt** sends the prompt exactly as "
                            "typed.")
            self.infotext_fields = [(people, iris360.INFO_PEOPLE), (raw, iris360.INFO_RAW)]
            return [people, raw]

        def before_process(self, p, *args):
            iris360.before_process(p)

        def before_process_batch(self, p, *args, **kwargs):
            iris360.before_process_batch(p)

        def process_batch(self, p, people=False, raw=False, **kwargs):
            iris360.process_batch(p, raw=raw, people=people)

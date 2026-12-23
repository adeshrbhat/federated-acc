import sys, pathlib
sys.path.insert(0,str(pathlib.Path('dashboard').resolve()))
from streamlit.testing.v1 import AppTest
a=AppTest.from_file(str(pathlib.Path("dashboard/app.py").resolve()),default_timeout=40).run()
assert not a.exception, a.exception
for i in range(12):
    a.button(key=f"nav{i}").click().run()
    assert not a.exception,a.exception
    print(i,len(a.markdown),flush=True)
a.button(key="nav1").click().run()
print([b.label for b in a.button if b.key is None or not b.key.startswith("nav")])

next(b for b in a.button if b.label=="Predict future space gap").click().run(timeout=90)
assert not a.exception and any("one-second forecast" in m.value for m in a.markdown), a.exception
print("Prediction passed",flush=True)
if "--training" in sys.argv:
    import time
    a.button(key="nav5").click().run()
    a.text_input[0].set_value(f"lab_smoke_{int(time.time())}")
    a.slider[0].set_value(2)
    a.slider[1].set_value(1)
    next(b for b in a.button if b.label=="Start federated training").click().run(timeout=180)
    print(ascii([m.value[-240:] for m in a.markdown if "netfoot" in m.value or "acc-process-panel" in m.value]))
    assert not a.exception and any("Completed" in m.value and "R² " in m.value for m in a.markdown),a.exception

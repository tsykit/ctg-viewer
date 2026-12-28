# Sources and licences

This repository as a whole may only be used for non-commercial purposes, because it contains weights derived from CTG-FM.

| Part | Files | Source | Licence |
|---|---|---|---|
| Recordings (165 of 552) | `data/c*.json`, `data/index.json` | CTU-UHB Intrapartum Cardiotocography Database, [PhysioNet](https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/), Chudacek et al. 2014, [doi:10.1186/1471-2393-14-16](https://doi.org/10.1186/1471-2393-14-16). Converted to JSON | ODC-BY 1.0 |
| CTG-FM encoder | `data/final/ctgfm.json` | Bao et al., [BaoXinQi/CTG-FM](https://github.com/BaoXinQi/CTG-FM), commit 60c7b83. Changes: converted to ONNX, outcome layer added and trained by us | CC BY-NC 4.0, [text](licenses/CTG-FM.txt) |
| CTG Agent Challenge baseline | `data/final/challenge.json` | [wenlizeng/ctg-agent-fetal-assessment-baseline](https://github.com/wenlizeng/ctg-agent-fetal-assessment-baseline), commit ff9dcf2c. Changes: converted to ONNX | GPL-3.0, [text](https://www.gnu.org/licenses/gpl-3.0.txt) |
| Measurements and model designs | `engine.js`, `models.js`, `data/final/` | Based on [A3301/ctg-transparent-models](https://github.com/A3301/ctg-transparent-models), Akdagli, Yanik, Yildiz, commit 7ad1b9d. Changes: rewritten for the browser, models trained again by us | MIT, [text](licenses/ctg-transparent-models.txt) |
| ONNX Runtime Web 1.27.0 | `ort.js`, `ort.wasm` | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT |
| CTG levels | `data/rules.json` | JSOG 2010, Okai et al., J Obstet Gynaecol Res 36:925 | cited |

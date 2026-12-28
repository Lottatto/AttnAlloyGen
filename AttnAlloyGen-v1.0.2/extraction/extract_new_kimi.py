"""Stage 2 only. Requests are disabled unless --live is explicitly set."""
import argparse
import json
import os
from pathlib import Path
import pandas as pd

SYSTEM = '你是一个化学信息提取专家，我会给你一份论文pdf，根据所给论文的json数据信息{inf_data}，与表格中每一行的合金成分、测试方法与腐蚀速率相对应，补全数据{inf_data}。'
FIELDS = ["Alloy composition", "Deformation Process", "Heat Treatment Process",
          "Heat Treatment Time", "Heat Treatment Temperature", "Corrosion Rate (mm/y)",
          "Test method", "Immersion Time", "Immersion Temperature"]


def prompt(rows):
    inf_data = []
    for data in rows:
        inf_json={
            "Alloy composition": data['Alloy composition'],
            "Deformation Process": data['Deformation Process'],
            "Deformation temperature": None,
            "Deformation Time": None,
            "Heat Treatment Process": data['Heat Treatment Process'],
            "Heat Treatment Time": data['Heat Treatment Time'],
            "Heat Treatment Temperature": data['Heat Treatment Temperature'],
            "Corrosion Rate": data['Corrosion Rate (mm/y)'],
            "Test method": data['Test method'],
            "Immersion Time": data['Immersion Time'],
            "Immersion Temperature": data['Immersion Temperature']
        }
        inf_data.append(inf_json)
    return f"提取要以表格每一行中的合金成分、测试方法与腐蚀速率为准！Alloy composition在表格的A列，与Corrosion Rate在表格的BE列，测试方法在表格的AX列，一定要根据这些已有信息去文献中寻找并补全与这些信息对应的信息。（Corrosion Rate可能在文章中的文本、表格、图片中出现。若文章中的Corrosion Rate是以current density形式出现的，则要将表格信息中的Corrosion Rate的数值除以0.02285得到文章中的current density,即current density(单位：μA/cm*2)*0.02285=corrision rate(单位：mm/y),再与文章中的current density比对，从而提取对应的信息，如果是这种情况，我要看到你在提取之前计算出文章中current density的过程，这种情况下每一行都要计算。有时文章中的current density还会出现在图片中，请注意观察。）第一个信息是浸泡测试的时间与温度，根据表格中的合金成分，腐蚀速率与测试方法（测试方法中pw为失重测试，ph为析氢测试，pi为电化学测试），在文章中找到对应的浸泡测试的时间与温度，浸泡测试的时间与温度一定要与表格中给定的测试方法与腐蚀速率都要相对应，其中电化学测试方法的浸泡时间是指OCP测试持续的时间,有时候文章没有明确给出数值但是会出现在图片中。如果文章中不存在腐蚀速率，就要与表格中给定的测试方法和通过表格中腐蚀速率值计算出的腐蚀电流密度相对应，不要找错了，并且是一一对应，在一行中不可能出现两个浸泡时间，需要做好判断。格式例如{'Alloy Composition:Mg-1.72Zn-0.86Ca','Corrosion Rate:2.47','Test method:pw','Immersion Time:168h','Immersion Temperature:25°C'}。第二个信息是变形加工与热处理，这部分信息一般会在文献中第二部分的第一小节，即材料准备或制备中。变形加工的信息条件一定要与其腐蚀速率相对应。我们要考虑三种情况。1.无变形加工，变形加工处信息默认提取为as-cast，如果文章中有提到as-cast的具体方法，如recast,die-cast,gravity cast等，则需要提取出具体的cast方法。例如{'Alloy Composition:Mg-1.72Zn-0.86Ca','Corrosion Rate:2.47','Test method:pw','Immersion Time:168h','Immersion Temperature:25°C','Deformation process:as-cast','Deformation temperature:','Deformation Time:'},2.变形加工条件只有一种，提取变形加工名称及温度与时间，例如{'Alloy Composition:Mg-1.72Zn-0.86Ca','Corrosion Rate:2.47','Test method:pw','Immersion Time:168h','Immersion Temperature:25°C','Deformation process:rolling','Deformation temperature:350°C','Deformation Time:'},3.有多种变形加工条件，提取出相应的变形过程和不同的条件，例如{'Alloy Composition:Mg-1.72Zn-0.86Ca','Corrosion Rate:2.47','Test method:pw','Immersion Time:168h','Immersion Temperature:25°C','Deformation process:rolling','Deformation temperature:350°C','Deformation Time:0.5h'},{'Alloy Composition:Mg-1.72Zn-0.86Ca','Corrosion Rate:2.47','Test method:pw','Immersion Time:168h','Immersion Temperature:25°C','Deformation process:rolling','Deformation temperature:350°C','Deformation Time:1h'}，注意每个条件是一个单独的json，请不要写入一个json。如果变形加工之后存在热处理，则在json中加入与腐蚀速率相对应的变形加工后的热处理的工艺、时间与温度，注意不考虑在变形加工过程之前的热处理过程！例如{'Alloy Composition:Mg-1.72Zn-0.86Ca','Corrosion Rate:2.47','Test method:pw','Immersion Time:168h','Immersion Temperature:25°C','Deformation process:rolling','Deformation temperature:350°C','Deformation Time:0.5h','Heat Treatment Process:solution-treated','Heat Treatment Time:0.5h','Heat Treatment Temperature:300°C'}。最后请将所有结果整合到一起，表格中每一行对应一个{inf_data}格式，组合成json列表进行返回，补全数据{inf_data}。"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("--pdf-dir", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/extraction"))
    opt = parser.parse_args()
    df = pd.read_csv(opt.table) if opt.table.suffix.lower()==".csv" else pd.read_excel(opt.table)
    required = ["DOI", "Alloy composition", "Corrosion Rate (mm/y)", "Test method"]
    if df.empty or df[required].isna().any().any():
        raise ValueError("Missing DOI, composition, rate or test method")
    df = df.reindex(columns=["DOI"] + FIELDS).astype(object)
    df = df.where(df.notna(), None)
    opt.out.mkdir(exist_ok=True, parents=True)
    if opt.live:
        if not opt.pdf_dir or not os.getenv("MOONSHOT_API_KEY"):
            parser.error("Live use requires --pdf-dir and MOONSHOT_API_KEY")
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["MOONSHOT_API_KEY"], base_url="https://api.moonshot.cn/v1")
    for i, (doi, group) in enumerate(df.groupby("DOI", sort=False), start=1):
        filename = str(doi).replace("/", "_").replace(chr(92), "_") + ".pdf"
        dest = opt.out / f"paper_{i:04d}.json"
        user = prompt(group.to_dict("records"))
        record = dict(doi=str(doi), filename=filename, rows=len(group), system=SYSTEM, user=user,
                      model="moonshot-v1-32k", temperature=0.3, live=opt.live)
        if opt.live:
            file = client.files.create(file=opt.pdf_dir / filename, purpose="file-extract")
            text = client.files.content(file_id=file.id).text
            res = client.chat.completions.create(model=record["model"],temperature=0.3,
                messages=[{"role":"system","content":SYSTEM},{"role":"system","content":text},
                          {"role":"user","content":user}])
            record["response"] = res.choices[0].message.content
        dest.write_text(json.dumps(record,ensure_ascii=False,indent=2), encoding="utf-8")
        print(dest, len(group), "rows", "live" if opt.live else "offline preview")


if __name__ == "__main__":
    main()

import os, re, sys, random, warnings, argparse, pickle
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import RobustScaler, LabelEncoder, StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pymatgen.core.periodic_table import Element
from pymatgen.core.composition import Composition
from matminer.featurizers.composition import WenAlloys

# ── 路径 ──────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH    = os.path.join(SCRIPT_DIR, '..', 'data', 'database_colab_text_new1.xlsx')
WAE_WEIGHTS  = os.path.join(SCRIPT_DIR, '..', 'weights', 'WAE_model_weights_pw.pth')

# ── 常量 ──────────────────────────────────────────────────────
ELEMENTS = ['Mg','Al','Zn','Li','Y','Mn','Nd','Ce','Ca','Gd','Zr','Sc','Fe','Sn','In','La']
TARGET_COL = 'Corrosion Rate (mm/y)'
DOI_COL    = 'DOI'
CATEGORICAL_COLUMNS = [
    'Test method','Deformation Process','Heat Treatment Process',
    'Heat Treatment Time','Heat Treatment Temperature','Immersion Time'
]
EXCLUDED_DOIS = {
    '10.1007/s11665-025-13079-0','10.1007/s11665-026-13708-2',
    '10.1016/j.jma.2018.11.004', '10.1016/j.jmrt.2022.05.161',
}
DOI_YEAR_MAP = {
    '10.1002/maco.201609141':2016,'10.1002/sia.7075':2022,
    '10.1007/s11661-021-06548-3':2021,'10.1007/s11665-020-05034-y':2020,
    '10.1007/s11665-022-07081-z':2022,'10.1007/s11665-026-13543-5':2026,
    '10.1007/s40195-022-01451-1':2022,'10.1016/ j.jma.2022.12.005':2022,
    '10.1016/S1005-0302(12)60186-8':2012,'10.1016/j.apsusc.2016.01.283':2016,
    '10.1016/j.apsusc.2020.147761':2020,'10.1016/j.corcom.2022.10.002':2022,
    '10.1016/j.corsci.2011.10.033':2011,'10.1016/j.corsci.2017.01.022':2017,
    '10.1016/j.corsci.2020.108451':2020,'10.1016/j.corsci.2020.108487':2020,
    '10.1016/j.corsci.2020.108831':2020,'10.1016/j.corsci.2020.108958':2020,
    '10.1016/j.corsci.2020.108998':2020,'10.1016/j.corsci.2022.110861':2022,
    '10.1016/j.corsci.2023.111021':2023,'10.1016/j.corsci.2024.112180':2024,
    '10.1016/j.electacta.2025.146957':2025,'10.1016/j.jallcom.2020.153839':2020,
    '10.1016/j.jallcom.2020.154344':2020,'10.1016/j.jallcom.2020.156619':2020,
    '10.1016/j.jallcom.2024.174068':2024,'10.1016/j.jallcom.2025.180504':2025,
    '10.1016/j.jallcom.2026.187172':2026,'10.1016/j.jma.2016.12.002':2016,
    '10.1016/j.jma.2018.09.002':2018,'10.1016/j.jma.2020.03.014':2020,
    '10.1016/j.jma.2020.06.004':2020,'10.1016/j.jma.2022.08.003':2022,
    '10.1016/j.jma.2026.102035':2026,'10.1016/j.jmrt.2025.04.024':2025,
    '10.1016/j.jmst.2020.05.067':2020,'10.1016/j.jmst.2023.01.058':2023,
    '10.1016/j.jmst.2023.08.068':2023,'10.1016/j.jmst.2025.01.020':2025,
    '10.1016/j.jpcs.2021.109952':2021,'10.1016/j.matchar.2021.111294':2021,
    '10.1016/j.matchar.2022.112121':2022,'10.1016/j.matdes.2022.110980':2022,
    '10.1016/j.mtcomm.2024.111277':2024,'10.1016/j.scriptamat.2018.11.046':2018,
    '10.1038/s41529-026-00755-2':2026,'10.1088/2053-1591/ab51ab':2019,
    '10.11900/0412.1961.2024.00230':2024,'10.20964/2017.11.14':2017,
    '10.1016/j.jallcom.2020.158493':2020,'10.1016/S1003-6326(18)64696-5':2018,
}

ATOMIC_WEIGHTS = {e: Element(e).atomic_mass.real for e in ELEMENTS}
_aw = np.array([ATOMIC_WEIGHTS[e] for e in ELEMENTS])

# ── 各元素在α-Mg(hcp)中的最大平衡固溶度（wt%）──────────────────
# 数据来源：Mezbahul-Islam et al. 2014 (J.Materials); ASM Binary Phase Diagrams;
#           Rokhlin 2003; Okamoto 2000 (Desk Handbook)
# 说明：均为共晶/包晶温度附近的最大值（equilibrium solid solubility limit）
#       多元合金中实际固溶度可能更低，此处作为一阶近似（conservative estimate）
#       Fe固溶度极低（<0.002 wt%），视为有害杂质
MG_SOLUBILITY_WT = {
    'Al':  12.9,   # 共晶温度437°C时 11.8 at% = 12.9 wt% (Murray 1995)
    'Zn':   6.2,   # 共晶温度340°C时 6.2 wt% (Massalski 1986)
    'Li':   5.5,   # ~5.5 wt%（高于此值HCP→BCC相变，合金体系性质改变）
    'Y':   12.4,   # 包晶温度566°C时 ~12.4 wt% (Rokhlin 2003)
    'Mn':   2.2,   # 共晶温度651°C时 ~2.2 wt% (ASM)
    'Nd':   3.6,   # 共晶温度552°C时 ~3.6 wt% (Mezbahul-Islam 2014)
    'Ce':   0.74,  # 共晶温度592°C时 ~0.74 wt% (ASM) —— 固溶度较低
    'Ca':   1.35,  # 共晶温度516.5°C时 0.82 at% = 1.35 wt% (ScienceDirect review)
    'Gd':  23.5,   # 共晶温度548°C时 23.5 wt% (de Gruyter 2024)
    'Zr':   0.6,   # 包晶温度654°C时 ~0.6 wt% (Rokhlin 2003)
    'Sc':  24.0,   # 共晶温度 ~24 wt% (PMC 2022 single-phase RE alloys)
    'Fe':   0.002, # 几乎不固溶，有害杂质（Siebel, Zeitschrift für Metallkunde）
    'Sn':  14.5,   # 共晶温度561°C时 3.35 at% = 14.5 wt% (ScienceDirect review)
    'In':  19.4,   # ~19.4 wt% (Okamoto 2000)
    'La':   1.0,   # 共晶温度615°C时 ~1.0 wt% (ASM)
}

N_GEN = 500  # 每种方法生成的候选成分数

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ══════════════════════════════════════════════════════════════
# 1. 描述符计算（从原子分数直接计算所有13个数值特征）
# ══════════════════════════════════════════════════════════════
# 所有字典从 dataset.ipynb / add_line.ipynb 提取
_WF   = {'Sr':2.41,'Eu':2.43,'Ca':2.6,'La':2.64,'Sm':2.74,'Nd':2.86,'Pr':2.88,'Ho':2.91,
         'Li':2.92,'Er':2.92,'Tm':2.95,'Gd':2.96,'Ce':2.98,'Tb':2.98,'Dy':2.98,'Y':2.99,
         'Lu':3.03,'Sc':3.12,'Ti':3.5,'Hf':3.54,'Mg':3.55,'Zr':3.57,'In':3.7,'Ga':3.98,
         'Zn':4.01,'Al':4.04,'Bi':4.06,'Sn':4.07,'V':4.11,'Cr':4.11,'Mo':4.11,'Nb':4.15,
         'Ta':4.26,'Sb':4.3,'Fe':4.31,'Mn':4.32,'Ge':4.39,'As':4.4,'W':4.47,'Te':4.51,
         'Co':4.52,'Cu':4.53,'B':4.67,'Si':4.73,'Be':4.87,'Ni':4.98}
_MP   = {'Sr':777,'Eu':822,'Ca':842,'La':920,'Sm':1072,'Nd':1021,'Pr':931,'Ho':1470,
         'Li':180.5,'Er':1529,'Tm':1545,'Gd':1312,'Ce':795,'Tb':1356,'Dy':1407,'Y':1526,
         'Lu':1652,'Sc':1541,'Ti':1668,'Hf':2233,'Mg':650,'Zr':1855,'In':156.6,'Ga':29.8,
         'Zn':419.5,'Al':660.3,'Bi':271.4,'Sn':231.9,'V':1910,'Cr':1907,'Mo':2623,'Nb':2477,
         'Ta':3017,'Sb':630.6,'Fe':1538,'Mn':1246,'Ge':938.3,'As':817,'W':3422,'Te':449.5,
         'Co':1495,'Cu':1084.6,'B':2076,'Si':1414,'Be':1287,'Ni':1455}
_BP   = {'Sr':1382,'Eu':1529,'Ca':1484,'La':3464,'Sm':1794,'Nd':3074,'Pr':3290,'Ho':2700,
         'Li':1342,'Er':2868,'Tm':1950,'Gd':3273,'Ce':3426,'Tb':3230,'Dy':2562,'Y':3338,
         'Lu':3402,'Sc':2830,'Ti':3287,'Hf':4602,'Mg':1091,'Zr':4409,'In':2072,'Ga':2204,
         'Zn':907,'Al':2470,'Bi':1564,'Sn':2602,'V':3407,'Cr':2671,'Mo':4639,'Nb':4744,
         'Ta':5455,'Sb':1587,'Fe':2862,'Mn':2061,'Ge':2820,'As':614,'W':5555,'Te':988,
         'Co':2927,'Cu':2562,'B':4000,'Si':3265,'Be':2471,'Ni':2913}
_FE   = {'Sr':1.15,'Eu':0.95,'Ca':1.34,'La':1.65,'Sm':0.92,'Nd':1.21,'Pr':1.05,'Ho':1.50,
         'Li':4.74,'Er':1.21,'Tm':1.30,'Gd':1.10,'Ce':1.11,'Tb':1.12,'Dy':1.20,'Y':1.58,
         'Lu':1.20,'Sc':1.56,'Ti':1.63,'Hf':1.45,'Mg':7.08,'Zr':1.58,'In':1.34,'Ga':1.63,
         'Zn':7.50,'Al':11.70,'Bi':1.35,'Sn':1.13,'V':1.30,'Cr':1.48,'Mo':0.68,'Nb':1.40,
         'Ta':1.53,'Sb':1.15,'Fe':2.20,'Mn':1.19,'Ge':1.60,'As':1.11,'W':1.34,'Te':0.92,
         'Co':1.49,'Cu':7.00,'B':2.90,'Si':1.25,'Be':14.30,'Ni':5.10}
_DENS = {'Sr':2.64,'Eu':5.244,'Ca':2.6,'La':6.145,'Sm':7.52,'Nd':7.01,'Pr':6.773,'Ho':8.795,
         'Li':0.534,'Er':9.066,'Tm':9.321,'Gd':7.895,'Ce':6.77,'Tb':8.229,'Dy':8.55,'Y':4.469,
         'Lu':9.84,'Sc':2.989,'Ti':4.506,'Hf':13.31,'Mg':1.738,'Zr':6.52,'In':7.31,'Ga':5.904,
         'Zn':7.14,'Al':2.70,'Sn':7.265,'Fe':7.87,'Mn':7.21,'Co':8.86,'Cu':8.96,'Ni':8.912}
_SE   = {'Sr':0.35,'Eu':0.49,'Ca':0.47,'La':0.73,'Sm':0.88,'Nd':0.87,'Pr':0.83,'Ho':1.01,
         'Li':0.5,'Er':1.04,'Gd':0.86,'Ce':1.09,'Tb':0.98,'Dy':1.01,'Y':1.0,'Lu':1.11,
         'Sc':1.25,'Ti':2.0,'Mg':0.59,'Zr':1.61,'In':0.31,'Zn':0.44,'Al':0.8,'Sn':0.55,
         'Nb':0.87,'Fe':2.53,'Mn':3.49,'Co':2.34,'Bi':0.24}
_ADS  = {'Sr':-0.337,'Eu':-0.520,'Ca':-0.375,'La':-0.612,'Sm':-0.744,'Nd':4.336,
         'Pr':-0.778,'Ho':-0.696,'Li':-0.286,'Er':-1.025,'Gd':-0.639,'Ce':-0.596,
         'Tb':-0.680,'Dy':-0.604,'Y':-0.757,'Lu':-1.151,'Sc':-0.783,'Ti':-0.784,
         'Mg':0.106,'Zr':-0.743,'In':0.569,'Zn':0.253,'Al':0.196,'Sn':-0.858,
         'Nb':-0.644,'Fe':-0.883,'Mn':-0.826,'Co':-0.578,'Bi':0.715}

# 预计算固定数组（加速批量计算）
_ie_arr  = np.array([Element(e).ionization_energies[0] for e in ELEMENTS])
_wf_arr  = np.array([_WF.get(e, 0)   for e in ELEMENTS])
_mp_arr  = np.array([_MP.get(e, 0)   for e in ELEMENTS])
_bp_arr  = np.array([_BP.get(e, 0)   for e in ELEMENTS])
_fe_arr  = np.array([_FE.get(e, 0)   for e in ELEMENTS])
_se_arr  = np.array([_SE.get(e, 0)   for e in ELEMENTS])
_ads_arr = np.array([_ADS.get(e, 0)  for e in ELEMENTS])
_ar_arr  = np.array([Element(e).atomic_radius.real for e in ELEMENTS])
_mg_ie   = Element('Mg').ionization_energies[0]
_dens_aw = np.array([Element(e).atomic_mass.real for e in ELEMENTS])
_dens_d  = np.array([_DENS.get(e, 1) for e in ELEMENTS])

# WenAlloys featurizer（ΔEN、AWM、VEC用它）
_wa = WenAlloys()


def compute_descriptors(comp_array):
    """
    输入: comp_array shape (N, 16) 原子分数（已归一化）
    输出: DataFrame，列名与 database_colab_text_new1.xlsx 的数值特征完全一致
    每一行对应一个候选成分的完整描述符。
    """
    N = len(comp_array)
    records = []

    for comp in comp_array:
        comp = np.clip(comp, 0, None)
        s = comp.sum()
        if s < 1e-10: comp = np.zeros(len(ELEMENTS)); comp[0] = 1.0
        else: comp = comp / s

        # WenAlloys特征（AWM, ΔEN, VEC）
        formula_parts = [f"{e}{comp[i]:.6f}"
                         for i, e in enumerate(ELEMENTS) if comp[i] > 1e-8]
        c = Composition(''.join(formula_parts))
        wa_res = dict(zip(_wa.feature_labels(), _wa.featurize(c)))

        # 密度（摩尔体积法）
        molar_mass = np.dot(comp, _dens_aw)
        molar_vol  = sum(comp[i] * _dens_aw[i] / _dens_d[i]
                         for i in range(len(ELEMENTS)) if _dens_d[i] > 0)
        density = molar_mass / molar_vol if molar_vol > 0 else 0

        records.append({
            'Atomic weight mean':              wa_res['Atomic weight mean'],
            'Electronegativity local mismatch':wa_res['Electronegativity local mismatch'],
            'VEC mean':                        wa_res['VEC mean'],
            'Average Ionization Energy':       np.dot(comp, _ie_arr),
            'Average Work Function':           np.dot(comp, _wf_arr),
            'Average IE Difference from Mg':   np.dot(comp, np.abs(_ie_arr - _mg_ie)),
            'Density':                         density,
            'Average Melting Point':           np.dot(comp, _mp_arr),
            'Average Boiling Point':           np.dot(comp, _bp_arr),
            'Average Fermi Energy':            np.dot(comp, _fe_arr),
            'Average Atomic Radius':           np.dot(comp, _ar_arr),
            'Average Surface Energy':          np.dot(comp, _se_arr),
            'Average Adsorption Energy':       np.dot(comp, _ads_arr),
        })

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════
# 2. 数据加载
# ══════════════════════════════════════════════════════════════
def _std_immersion(t):
    t = str(t).strip().lower()
    for p, fn in [(r'(\d+(?:\.\d+)?)\s*h(?:ours?)?', lambda m: f"{float(m.group(1)):.0f} hours"),
                  (r'(\d+(?:\.\d+)?)\s*d(?:ays?)?',  lambda m: f"{int(float(m.group(1))*24)} hours")]:
        m = re.search(p, t)
        if m: return fn(m)
    return t

def _std_ht(t):
    t = str(t).strip().lower()
    for p, r in [(r'\bt4\b','solution-treated'),(r'\bt6\b','solution-treated+aging'),
                 (r'solution\s*treat','solution-treated'),(r'anneal','annealed'),
                 (r'aging|aged','aging'),(r'no\s*heat\s*treat|as[\s-]?cast','no heat treatment')]:
        if re.search(p, t): return r
    return t

def _std_temp(t):
    t = str(t).strip()
    if re.search(r'no|none|without|as.cast|n/a', t, re.I): return 'No heat treatment temperature'
    m = re.findall(r'(\d+(?:\.\d+)?)\s*°?\s*[Cc]', t)
    return '+'.join([f"{float(x):.0f}°C" for x in m]) if m else t

def _std_time(t):
    t = str(t).strip()
    if re.search(r'no|none|without|as.cast|n/a', t, re.I): return 'No heat treatment time'
    def _n(s):
        s = str(s).strip().lower()
        m = re.search(r'(\d+(?:\.\d+)?)\s*h', s)
        if m: return f"{float(m.group(1)):.0f} hours"
        m = re.search(r'(\d+(?:\.\d+)?)\s*min', s)
        if m: return f"{float(m.group(1)):.0f} min"
        return s
    return '+'.join([_n(p) for p in re.split(r'[+,;/]', t) if p.strip()])

def _std_deform(t):
    t = str(t).strip().lower()
    for p, r in [(r'cast(?:ed|ing)?|as[\s-]?cast','cast'),(r'roll(?:ed|ing)?','rolling'),
                 (r'extrud(?:ed|ing)|extrusion','extruded')]:
        if re.search(p, t, re.I): return r
    return t

def load_data(path=DATA_PATH):
    df = pd.read_excel(path)
    for col in df.columns:
        if df[col].dtype == 'object':
            mv = df[col].mode()
            df[col] = df[col].fillna(mv[0] if not mv.empty else 'unknown')
        else:
            try: df[col] = df[col].fillna(df[col].median())
            except: pass
    df = df[df[TARGET_COL] <= 30]
    df = df[df[TARGET_COL] <= df[TARGET_COL].mean() + 2.5*df[TARGET_COL].std()]
    df = df[df['Test method'] == 'pw'].copy()
    for col, fn in [('Immersion Time',_std_immersion),('Heat Treatment Process',_std_ht),
                    ('Heat Treatment Temperature',_std_temp),('Heat Treatment Time',_std_time),
                    ('Deformation Process',_std_deform)]:
        if col in df.columns: df[col] = df[col].apply(fn)
    df = df[~df[DOI_COL].isin(EXCLUDED_DOIS)].copy()
    df['year'] = df[DOI_COL].map(DOI_YEAR_MAP)
    df = df[df['year'].notna()].reset_index(drop=True)
    return df



# ══════════════════════════════════════════════════════════════
# 3. WAE 定义 & 加载
# ══════════════════════════════════════════════════════════════
class _CBN(nn.Module):
    def forward(self, x):
        if x.size(0) == 1:
            x = x.repeat(2, 1)
            m = x.mean(0, keepdim=True); v = x.var(0, keepdim=True, unbiased=False)
            return ((x - m) / (v + 1e-5).sqrt())[0:1]
        m = x.mean(0, keepdim=True); v = x.var(0, keepdim=True, unbiased=False)
        return (x - m) / (v + 1e-5).sqrt()

class _Softmax(nn.Module):
    def forward(self, x):
        if len(x.shape) == 1: x = x.unsqueeze(0)
        x = F.softmax(x, dim=1); return x / x.sum(dim=1, keepdim=True)

class WAE(nn.Module):
    def __init__(self, input_size=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 128), nn.BatchNorm1d(128, track_running_stats=False),
            nn.LeakyReLU(0.0), nn.Dropout(0.01),
            nn.Linear(128, 64), nn.BatchNorm1d(64, track_running_stats=False),
            nn.LeakyReLU(0.0), nn.Dropout(0.01), nn.Linear(64, 7))
        self.decoder = nn.Sequential(
            nn.Linear(7, 64), nn.BatchNorm1d(64, track_running_stats=False), nn.LeakyReLU(0.0),
            nn.Linear(64, 128), nn.BatchNorm1d(128, track_running_stats=False), nn.LeakyReLU(0.0),
            nn.Linear(128, input_size), _Softmax())
    def forward(self, x):
        if len(x.shape) == 1: x = x.unsqueeze(0)
        z = self.encoder(x); return self.decoder(z), z

def _replace_bn(m):
    for name, child in m.named_children():
        if isinstance(child, nn.BatchNorm1d): setattr(m, name, _CBN())
        else: _replace_bn(child)

def load_wae(path=WAE_WEIGHTS):
    wae = WAE(16)
    if not os.path.exists(path):
        raise FileNotFoundError(f"WAE权重文件不存在：{path}。请先运行train_wae.py或检查文件名。")
    wae.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    _replace_bn(wae.encoder); _replace_bn(wae.decoder)
    wae.eval().to(device)
    return wae


# ══════════════════════════════════════════════════════════════
# 5. 物理约束
# ══════════════════════════════════════════════════════════════
def atomic_to_wt(comp):
    w = comp * _aw; return w / (w.sum() + 1e-10)

def is_valid(comp, mg_lo=0.90, mg_hi=0.99):
    """硬约束：用于评估指标统计
    Mg wt%: [mg_lo, mg_hi]（默认90-99%），主合金元素 ≤10%，次要元素总和 ≤3%
    mg_lo/mg_hi 供敏感性分析时调整，正常使用保持默认值。
    """
    comp = np.clip(comp, 0, None)
    if comp.sum() < 1e-10: return False
    comp = comp / comp.sum()
    wt = atomic_to_wt(comp)
    if wt[0] < mg_lo or wt[0] > mg_hi: return False
    non_mg = np.sort(wt[1:])[::-1]
    if len(non_mg) > 0 and non_mg[0] > 0.10: return False
    if len(non_mg) > 1 and non_mg[1:].sum() > 0.03: return False
    return True

def post_process_comp(comp, mg_lo=0.90, mg_hi=0.99):
    """
    后处理：把WAE解码出来的成分强制修正到满足物理约束。
    Mg wt%: 90-99%，主合金元素 ≤10%，次要元素总和 ≤3%
    Fe直接归零（在Mg合金里是有害杂质，不作为合金元素添加）
    mg_lo/mg_hi 供敏感性分析时调整约束范围，正常使用保持默认值。
    """
    comp = np.maximum(comp, 0)
    if comp.sum() < 1e-10: return comp

    fe_idx = ELEMENTS.index('Fe')
    comp[fe_idx] = 0.0
    comp = comp / comp.sum()

    wt = atomic_to_wt(comp)
    mg_wt = wt[0]

    # 修正Mg含量：目标非Mg比例 = 0.08（使Mg约达到0.92），与原逻辑完全一致
    if mg_wt < mg_lo:
        target_nonmg = 0.08
        scale = target_nonmg / (1 - mg_wt + 1e-10)
        for i in range(1, len(comp)): comp[i] *= scale
    elif mg_wt > mg_hi:
        target_nonmg = 0.03
        scale = target_nonmg / (1 - mg_wt + 1e-10)
        for i in range(1, len(comp)): comp[i] *= scale

    comp = comp / (comp.sum() + 1e-10)

    wt = atomic_to_wt(comp)
    non_mg_idx = list(range(1, len(ELEMENTS)))
    sorted_idx = sorted(non_mg_idx, key=lambda i: wt[i], reverse=True)

    if wt[sorted_idx[0]] > 0.10:
        scale = 0.10 / (wt[sorted_idx[0]] + 1e-10)
        comp[sorted_idx[0]] *= scale

    secondary_idx = sorted_idx[1:]
    wt = atomic_to_wt(comp / (comp.sum() + 1e-10))
    total_sec = sum(wt[i] for i in secondary_idx)
    if total_sec > 0.03:
        scale = 0.03 / (total_sec + 1e-10)
        for i in secondary_idx: comp[i] *= scale

    comp = comp / (comp.sum() + 1e-10)
    wt = atomic_to_wt(comp)
    comp[wt < 0.005] = 0

    comp = comp / (comp.sum() + 1e-10)
    wt = atomic_to_wt(comp)
    non_mg_wt = [(i, wt[i]) for i in range(1, len(ELEMENTS)) if wt[i] > 0]
    non_mg_wt.sort(key=lambda x: x[1], reverse=True)
    keep_idx = {x[0] for x in non_mg_wt[:2]}  # 保留前3个，允许四元合金
    for i in range(1, len(ELEMENTS)):
        if i not in keep_idx: comp[i] = 0

    comp = comp / (comp.sum() + 1e-10)
    return comp

def score_comp(comp, mg_lo=0.90, mg_hi=0.99):
    """
    软评分函数：用于MCMC接受准则。
    mg_lo/mg_hi 供敏感性分析时调整约束范围，正常使用保持默认值。
    默认值下行为与原版本完全一致。
    """
    comp = np.clip(comp, 0, None)
    if comp.sum() < 1e-10: return 1e-10
    comp = comp / comp.sum()
    wt = atomic_to_wt(comp)
    mg_wt = wt[0]
    non_mg = np.sort(wt[1:])[::-1]
    main_alloy = non_mg[0] if len(non_mg) > 0 else 0
    secondary  = non_mg[1:].sum() if len(non_mg) > 1 else 0

    if secondary > 0.03: return 1e-10
    if mg_wt < 0.80 or mg_wt > 0.999: return 1e-10

    # mg_score：原版hardcode边界，默认值下完全不变
    if mg_wt < mg_lo:
        mg_score = 0.1
    elif mg_wt < mg_lo + 0.02:
        mg_score = 0.4 + (mg_wt - mg_lo) * 30
    elif mg_wt > mg_hi - 0.02:
        mg_score = 1.0 - (mg_wt - (mg_hi - 0.02)) * 90
    else:
        mg_score = 1.0
    mg_score = max(mg_score, 1e-10)

    if main_alloy <= 0.10:
        alloy_score = 1.0
    elif main_alloy <= 0.12:
        alloy_score = 1.0 - (main_alloy - 0.10) / 0.02
    else:
        return 1e-10

    comp_score = mg_score * 0.7 + alloy_score * 0.3

    n_alloy_elems = int(np.sum(wt[1:] >= 0.005))
    variety_score = 1.0 if n_alloy_elems <= 3 else (0.7 if n_alloy_elems == 4
                    else 0.3)
    comp_score = comp_score * 0.7 + variety_score * 0.3

    return float(max(comp_score * (1 + np.random.normal(0, 0.01)), 1e-10))

def normalize_comp(c):
    c = np.clip(c, 0, None); s = c.sum()
    return c/s if s > 1e-10 else c


# ══════════════════════════════════════════════════════════════
# 6. 四种生成方法（统一物理约束）
# ══════════════════════════════════════════════════════════════
def generate_wae_mcmc(wae, train_comp, n=N_GEN, n_steps=8000):
    """
    多起点并行MCMC：从所有valid训练成分各起一条链，
    每条链贡献 n//n_chains 个样本，保证体系覆盖均匀，
    不再只围着WAE潜空间密度高的Ce/Gd区域转。
    """
    wae.eval()
    with torch.no_grad():
        z_all    = wae.encoder(torch.FloatTensor(train_comp).to(device))
        z_all_np = z_all.cpu().numpy()

    valid_mask    = np.array([is_valid(c) for c in train_comp])
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) == 0:
        valid_indices = np.arange(len(train_comp))

    # ── 决定并行链数和每链采样数 ──────────────────────────────
    # 按KMeans聚类均匀选起点，保证每个成分族都有链覆盖
    N_START = min(15, len(valid_indices))
    km_start = KMeans(n_clusters=N_START, random_state=42, n_init=10)
    km_start.fit(train_comp[valid_indices])
    cluster_labels = km_start.labels_
    # 每个族选离聚类中心最近的训练成分作为起点
    start_indices = []
    for ci in range(N_START):
        members = np.where(cluster_labels == ci)[0]
        center  = km_start.cluster_centers_[ci]
        dists   = np.linalg.norm(train_comp[valid_indices[members]] - center, axis=1)
        start_indices.append(valid_indices[members[np.argmin(dists)]])
    start_indices = np.array(start_indices)

    n_chains          = N_START
    samples_per_chain = max(1, (n + n_chains - 1) // n_chains)
    steps_per_chain   = max(600, n_steps // n_chains)

    print(f"    MCMC: {n_chains} chains × {steps_per_chain} steps, "
          f"{samples_per_chain} samples/chain | valid_train={len(valid_indices)}/{len(train_comp)}")

    all_samples = []

    for chain_i, vi in enumerate(start_indices):
        # 起点：直接用训练集成分（不走WAE编解码，保证score>0）
        cur_c = normalize_comp(train_comp[vi].copy())
        cur_z = z_all_np[vi].copy()
        cur_s = score_comp(cur_c)

        chain_samples = []
        T, n_acc, n_att = 2.0, 0, 0

        for step in range(steps_per_chain):
            n_att += 1
            r = np.random.rand()

            if r < 0.50:
                # 成分空间局部扰动
                sigma = np.random.choice([0.01, 0.02, 0.03, 0.04])
                pc = normalize_comp(cur_c + np.random.randn(len(ELEMENTS)) * sigma)
                if not is_valid(pc):
                    pc = post_process_comp(pc)
                with torch.no_grad():
                    pz = wae.encoder(
                        torch.FloatTensor(pc).unsqueeze(0).to(device)).cpu().numpy().flatten()

            elif r < 0.85:
                # WAE潜空间游走
                pz = cur_z + np.random.randn(7) * 0.35
                with torch.no_grad():
                    pc = wae.decoder(
                        torch.FloatTensor(pz).unsqueeze(0).to(device))[0].cpu().numpy().flatten()
                pc = post_process_comp(pc)

            else:
                # 全局跳转：随机选一个valid训练成分
                idx  = np.random.choice(valid_indices)
                base = train_comp[idx].copy()
                pc   = normalize_comp(base + np.random.randn(len(ELEMENTS)) * 0.01)
                if not is_valid(pc):
                    pc = normalize_comp(base.copy())
                with torch.no_grad():
                    pz = wae.encoder(
                        torch.FloatTensor(pc).unsqueeze(0).to(device)).cpu().numpy().flatten()

            ps = score_comp(pc)

            if cur_s > 1e-9:
                accept_ratio = min(1.0, (ps / cur_s) ** (1.0 / T))
            else:
                accept_ratio = 1.0
            if np.random.rand() < accept_ratio:
                cur_z, cur_c, cur_s = pz, pc, ps
                n_acc += 1

            if is_valid(cur_c):
                chain_samples.append(
                    normalize_comp(post_process_comp(cur_c.copy())))

            # 动态调温
            if (step + 1) % 100 == 0:
                ar = n_acc / max(1, n_att)
                T  = max(T * 1.1 if ar < 0.2 else (T * 0.9 if ar > 0.5 else T), 0.5)
                n_acc = n_att = 0

            if len(chain_samples) >= samples_per_chain:
                break

        # 补足：直接用起点训练成分加小扰动
        while len(chain_samples) < samples_per_chain:
            cand = normalize_comp(train_comp[vi] + np.random.randn(len(ELEMENTS)) * 0.005)
            cand = post_process_comp(cand if is_valid(cand) else normalize_comp(train_comp[vi].copy()))
            chain_samples.append(normalize_comp(cand))

        all_samples.extend(chain_samples[:samples_per_chain])

    # 去重（tolerance=0.001）+ 补足，不影响全局随机状态
    _rng_state     = np.random.get_state()
    _torch_state   = torch.get_rng_state()
    _random_state  = random.getstate()

    all_samples = np.array(all_samples)
    keep = [0]
    for i in range(1, len(all_samples)):
        if not any(np.all(np.abs(all_samples[i] - all_samples[j]) < 0.001) for j in keep):
            keep.append(i)
    all_samples = all_samples[keep]

    # 如果样本超出n，随机打乱后截取
    if len(all_samples) > n:
        idx = np.random.choice(len(all_samples), n, replace=False)
        all_samples = all_samples[idx]
    elif len(all_samples) < n:
        # 补足（加小扰动避免引入重复）
        extra = []
        while len(extra) < n - len(all_samples):
            base = all_samples[np.random.randint(len(all_samples))]
            cand = normalize_comp(base + np.random.randn(len(ELEMENTS)) * 0.005)
            cand = post_process_comp(cand)
            if is_valid(cand):
                extra.append(cand)
        all_samples = np.vstack([all_samples, np.array(extra)])

    # 恢复随机状态，保证后续方法结果不受影响
    np.random.set_state(_rng_state)
    torch.set_rng_state(_torch_state)
    random.setstate(_random_state)

    return all_samples[:n]

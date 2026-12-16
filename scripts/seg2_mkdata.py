# kanで、本体のMLと同じ特徴量からperovskite Y/N の予測するためのデータセット作成
# また、MXM角とMX結合長もとる　abc alph beta gamma volume
# @belle3 $ sudo docker run -it --rm --name 0924 -v ~/2509:/usr/src/app sk:0.2 /bin/bash
# pip install pandas numpy pymatgen openpyxl

import pandas as pd
# import shutil
# import pymatgen as mg
import numpy as np
# import seaborn as sns
import os
# import matplotlib.pyplot as plt
from pymatgen.io.vasp import Poscar
# from pymatgen.io.cif import CifWriter
from pymatgen.core.periodic_table import Element
import math

# # CGCNNのatomic featureを参考にした特徴量　目的変数はEg---------------------------------------
# # ver.1 cifを作れる全レコード---------------------------------------
f = open('../data/jz7b02203_si_003.txt')
text=f.read()
f.close()
df = pd.read_excel('../data/jz7b02203_si_002.xlsx', index_col=0)
#target="Perovskite"
list_index=[]
list_val=[]
li_s=[]
li_d=[]
is_single=[]
li_gap=[]
li_diff=[]
lt,lo=[],[]
dicblock={'s': 1,"p":2,"d":3,"f":4}
li_opted=[]
li_diff_opted=[]
is_opted=[]
dic_st={}
# 金属・ハロゲンの元素リスト
metal_list = ["Be", "B",  "Mg", "Al", "Si", "P", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni",
"Cu", "Zn", "Ga", "Ge", "As", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
"In", "Sn", "Sb", "Ba", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi"
]  # "C", "N",扱いどうしよう★
halogen_list = ["Cl","Br","I"]

# def angle_between(v1, v2):
#     # 角度（deg）を計算
#     cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
#     cos_theta = np.clip(cos_theta, -1.0, 1.0)  # 数値誤差補正
#     return np.degrees(np.arccos(cos_theta))
def angle_between_vectors(v1, v2):
    # 安全な内積→角度（deg）
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return np.nan
    cos_th = np.dot(v1, v2) / denom
    cos_th = np.clip(cos_th, -1.0, 1.0)
    return np.degrees(np.arccos(cos_th))
for i,te in enumerate(text.split('--------------------------------------------------------------\n')):
    if len(te)==0:
        #print("fin")
        break
    
    a=te.split()[0]
    li_opted.append(a)
    p = Poscar.from_str(te)
    # 格子ベクトル情報の取得
    lattice = p.structure.lattice
    la = lattice.a
    b = lattice.b
    c = lattice.c
    alpha = lattice.alpha
    beta = lattice.beta
    gamma = lattice.gamma
    volume = lattice.volume
    # ===== 2) 金属原子を特定 =====
    metal_sites = [site for site in p.structure if site.species_string in metal_list]
    halogen_sites = [site for site in p.structure if site.species_string in halogen_list]
    # for  site in p.structure :
    #  print(site.species_string)
    # 金属1種類想定。複数ある場合は最初を代表
    if len(metal_sites) == 0 or len(halogen_sites) < 6:
        continue

    # 代表として1つ目の金属原子を選択
    metal_site = metal_sites[0]

    # ===== 3) ハロゲンとの距離を計算 =====
    # distances = []
    # for h in halogen_sites:
    #     dist = metal_site.distance(h)
    #     distances.append(dist)

    # # ハロゲン6つまで最近接を抽出
    # distances = sorted(distances)[:6]
    # mean_d = np.mean(distances)
    # var_d = np.var(distances, ddof=0)  # 不偏分散なら ddof=1


    # ハロゲン6つを距離で絞り込み
    halogen_sites = sorted(
        halogen_sites, key=lambda x: metal_site.distance(x)
    )[:6]

    # # ハロゲン-M の距離
    # dists = [metal_site.distance(h) for h in halogen_sites]
    # mean_d = np.mean(dists)
    # var_d = np.var(dists, ddof=0)

    # # X–M–X 角度（6個のハロゲンからすべての組み合わせ）
    # angles = []
    # for ii in range(len(halogen_sites)):
    #     for j in range(ii+1, len(halogen_sites)):
    #         v1 = halogen_sites[ii].coords - metal_site.coords
    #         v2 = halogen_sites[j].coords - metal_site.coords
    #         angles.append(angle_between(v1, v2))
    #         print(halogen_sites[ii].species_string,halogen_sites[j].species_string,metal_site.species_string)
    # mean_angle = np.mean(angles) if angles else np.nan
    # var_angle = np.var(angles, ddof=0) if angles else np.nan
    # print(a,angles)
    
    # if i>4:
    #     raise ValueError
    

    # 各ハロゲンについて、M に対する「最短画像へのベクトル」を作る
    vectors = []
    frac_M = metal_site.frac_coords
    for h in halogen_sites:
        frac_h = h.frac_coords
        # fractionalの差を最小像へラップ：Δf ∈ (-0.5, 0.5]
        delta_frac = frac_h - frac_M
        delta_frac = delta_frac - np.round(delta_frac)  # 最小像に折り返し
        # Δf を格子ベクトル（Å）に変換 → これが M→X の最短ベクトル
        v_cart = p.structure.lattice.get_cartesian_coords(delta_frac)
        vectors.append(v_cart)

    # 距離統計（確認用）
    dists = [np.linalg.norm(v) for v in vectors]
    mean_d = np.mean(dists)
    var_d = np.var(dists, ddof=0)

    # X-M-X の角度：6個のハロゲンから全組合せの角度
    
    # 閾値設定（deg）
    tol_deg = 20.0  # 90±tol_deg を "90群"、180±tol_deg を "180群" とする
    angles = []
    n = len(vectors)
    for ii in range(n):
        for j in range(ii+1, n):
            angles.append(angle_between_vectors(vectors[ii], vectors[j]))
    # mean_angle = np.mean(angles) if angles else np.nan
    # var_angle = np.var(angles, ddof=0) if angles else np.nan
    # 90群と180群に分類
    angles = np.array(angles, dtype=float)      
    mask_90 = np.abs(angles - 90.0) <= tol_deg
    # mask_180 = np.abs(angles - 180.0) <= tol_deg

    angles_90 = angles[mask_90]
    angles_180 = angles[~mask_90]
    mean_a90 = np.mean(angles_90) if angles_90.size > 0 else np.nan
    var_a90 = np.var(angles_90, ddof=0) if angles_90.size > 0 else np.nan
    mean_a180=np.mean(angles_180) if angles_180.size > 0 else np.nan
    var_a180= np.var(angles_180, ddof=0) if angles_180.size > 0 else np.nan
    # print(a,angles)
    
    # if i>4:
    #     raise ValueError

    dic_st[a]=[la,b,c,alpha,beta,gamma,volume,mean_d,var_d,mean_a90,var_a90,mean_a180,var_a180]

li_opted=set(li_opted)
print("構造数",len(li_opted))
for i,te in enumerate(text.split('--------------------------------------------------------------\n')):
    if len(te)==0:
        print("fin")
        break
    
    a=te.split()[0]
    
    if a.startswith("Cs4"):
        Asite="Cs4"
        n_a=len(Asite)
        ir=1.88
    elif a.startswith("C4N4H24"):
        Asite="C4N4H24"
        n_a=len(Asite)
        ir=2.17#MA
    elif a.startswith("C4N8H20"):
        Asite="C4N8H20"
        n_a=len(Asite)
        ir=2.53#FA
    else:
        print("Error")
        raise ValueError
    
    if "Cl" in a or "Br" in a :
        
        if a[n_a:-4][-1]=='4':
            #single
            is_single.append(1)
            names=a[n_a:-5]
            atom = Element(names)
            atom2 = Element(names)
            single1=None
        else:
            is_single.append(0)
            names=a[n_a:-4].split('2')
            atom = Element(names[0])
            atom2 = Element(names[1])
            single1=Asite+names[0]+"4"+a[-4:]
            single2=Asite+names[1]+"4"+a[-4:]
        if "Cl" in a :
            xa=Element("Cl" )
        else:
            xa=Element("Br" )
        
        #print(dfall.loc["Cs4"+names[0]+"4"+a[-4:],"name"],dfall.loc[a,"name"],dfall.loc["Cs4"+names[1]+"4"+a[-4:],"name"])
        # list_val.append([df.loc[Asite+names[0]+"4"+a[-4:],target] if Asite+names[0]+"4"+a[-4:] in df.index else np.nan,
        # df.loc[a,target],
        # df.loc[Asite+names[1]+"4"+a[-4:],target] if Asite+names[1]+"4"+a[-4:] in df.index else np.nan,
        # names[0],names[1],atom.group,atom2.group,
        # int(df.loc[Asite+names[0]+"4"+a[-4:],'space_group'].split(',')[1].split(")")[0]) if Asite+names[0]+"4"+a[-4:] in df.index else np.nan,
        # int(df.loc[a,'space_group'].split(',')[1].split(")")[0]),
        # int(df.loc[Asite+names[1]+"4"+a[-4:],'space_group'].split(',')[1].split(")")[0]) if Asite+names[1]+"4"+a[-4:] in df.index else np.nan        
        # ])
        
        li_d.append(a)
        li_tmp=[ir,xa.group , xa.row , xa.X , xa.atomic_radius, xa.full_electronic_structure[-1][-1] ,xa.ionization_energy ,\
            xa.electron_affinity ,dicblock.get(xa.block) , xa.molar_volume]
        for aa ,b in zip([atom.group , atom.row , atom.X , atom.atomic_radius,\
            atom.full_electronic_structure[-1][-1] ,atom.ionization_energy ,\
            atom.electron_affinity ,dicblock.get(atom.block) , atom.molar_volume],[atom2.group , atom2.row , atom2.X , atom2.atomic_radius,\
            atom2.full_electronic_structure[-1][-1] ,atom2.ionization_energy ,\
            atom2.electron_affinity ,dicblock.get(atom2.block) , atom2.molar_volume]):
            # if type(aa)==type("s"):
            #     a=dicblock.get(aa)   
            #     b=dicblock.get(b)
            #     print(aa,b)
            li_tmp.extend([min(aa,b),max(aa,b),(aa+b)/2,abs(aa-b)])
        li_s.append(li_tmp)
        
    else:
        
        if a[n_a:-3][-1]=='4':
            #single
            is_single.append(1)
            names=a[n_a:-4]
            atom = Element(names)
            atom2 = Element(names)
            single1=None
        else:
            is_single.append(0)
            names=a[n_a:-3].split('2')
            atom = Element(names[0])
            atom2 = Element(names[1])
            single1=Asite+names[0]+"4"+a[-3:]
            single2=Asite+names[1]+"4"+a[-3:]
        xa=Element("I" )
        
        #print(names,"Cs4"+names[0]+"4"+a[-3:] ,"Cs4"+names[0]+"4"+a[-3:] in dfall.index)
        # list_val.append([dfall.loc[Asite+names[0]+"4"+a[-3:],target] if Asite+names[0]+"4"+a[-3:] in dfall.index else np.nan,
        # dfall.loc[a,target],
        # dfall.loc[Asite+names[1]+"4"+a[-3:],target] if Asite+names[1]+"4"+a[-3:] in dfall.index else np.nan,
        # names[0],names[1],atom.group,atom2.group,
        # int(dfall.loc[Asite+names[0]+"4"+a[-3:],'space_group'].split(',')[1].split(")")[0]) if Asite+names[0]+"4"+a[-3:] in dfall.index else np.nan,
        # int(dfall.loc[a,'space_group'].split(',')[1].split(")")[0]),
        # int(dfall.loc[Asite+names[1]+"4"+a[-3:],'space_group'].split(',')[1].split(")")[0]) if Asite+names[1]+"4"+a[-3:] in dfall.index else np.nan        
        # ])
        li_d.append(a)
        li_tmp=[ir,xa.group , xa.row , xa.X , xa.atomic_radius, xa.full_electronic_structure[-1][-1] ,xa.ionization_energy ,\
            xa.electron_affinity ,dicblock.get(xa.block)  , xa.molar_volume]
        for aa ,b in zip([atom.group , atom.row , atom.X , atom.atomic_radius,\
            atom.full_electronic_structure[-1][-1] ,atom.ionization_energy ,\
            atom.electron_affinity ,dicblock.get(atom.block) , atom.molar_volume],[atom2.group , atom2.row , atom2.X , atom2.atomic_radius,\
            atom2.full_electronic_structure[-1][-1] ,atom2.ionization_energy ,\
            atom2.electron_affinity ,dicblock.get(atom2.block) , atom2.molar_volume]):
            # if type(aa)==type("s"):
            #     a=dicblock.get(aa)   
            #     b=dicblock.get(b)
            li_tmp.extend([min(aa,b),max(aa,b),(aa+b)/2,abs(aa-b)])
        li_s.append(li_tmp)
    list_index.append(a)
    #gap=df.loc[a,target]#目的変数
    #li_gap.append(gap)
    # 目的変数２　差分
    if single1:
        
        #diff=df.loc[a,target] - (df.loc[single2,target]+df.loc[single1,target])/2
        # print(diff,single1,single2 ,a)
        #li_diff.append(diff)

        # tolerance factorとoctahedral factor
        rb=(atom.average_cationic_radius.real + atom2.average_cationic_radius.real)/2
        #print(ir, xa.average_anionic_radius.real,rb)
        t=(ir + xa.average_anionic_radius.real) /(math.sqrt(2)*(rb + xa.average_anionic_radius.real))
        o= rb / xa.average_anionic_radius.real
        lt.append(t)
        lo.append(o)
        f_opt=0
        if (single2 in li_opted) or (single1 in li_opted) and (not single1.startswith("C4N8H20")):
            f_opt=1
        is_opted.append(f_opt)
    
    
# print(li_d)#compositions

s=["a_radii","x_group" , "x_row" , "x_electron_negativity" , "x_atomic_radius", "x_outer_electron" ,"x_ionization_energy" ,\
            "x_electron_affinity" ,"x_block"  , "x_molar_volume"]
for i in ["b_group" , "b_row" , "b_electron_negativity" , "b_atomic_radius", "b_outer_electron" ,"b_ionization_energy" ,"b_electron_affinity" ,"b_block"  , "b_molar_volume"]:
    s.extend([i+"_min",i+"_max",i+"_mean",i+"_range"])

dfm=pd.DataFrame(li_s,columns=s,index=list_index)
# dfm.loc[:,"target"]=li_gap
dfm.loc[:,"is_single"]=is_single
#print(df.columns)
# df2_indexed = df.set_index('System')
dfm = dfm.join(df, how='left')  
print(dfm.shape,dfm.head())
# # DFをver.1とver.2に分ける---------------------------------------
new_columns=["a","b","c","alpha","beta","gamma","volume","mean_d","var_d","mean_a90","var_a90","mean_a180","var_a180"]
dfm["ind"]=dfm.index
dfm['sts'] = dfm['ind'].map(dic_st)
fill_list = [0]*11
dfm[new_columns] = pd.DataFrame(dfm["sts"].apply(lambda x: x if isinstance(x, list) else fill_list).tolist(), index=dfm.index)
# 2行うえで穴埋めしたけど消した方が良い
dfm.drop(dfm[dfm["a"] == 0].index, inplace=True)
dfm.drop(columns=['ind',"sts","is_single"]).to_excel("perov1.xlsx")

# dfm.drop('is_single', axis=1).to_excel("perov1.xlsx")
dftmp=dfm.drop('is_single', axis=1)


# dfm=dfm[dfm["is_single"]==0].drop('is_single', axis=1)
# dfm["t_factor"]=lt
# dfm["o_factor"]=lo
# dfm.to_excel("perov2.xlsx")#doubleのみ

# # optされた構造からもろもろの値をふよしたやつ　レコード数減ってる---------------------------------------
# ※perovskite y/nはすでについてる（toxiも）


# dftmp["ind"]=dftmp.index
# dftmp['sts'] = dftmp['ind'].map(dic_st)
# # リストの展開とカラム結合
# print(dftmp.loc[:,"sts"][:3])
# dftmp[new_columns] = pd.DataFrame(dftmp["sts"].tolist(), index=dftmp.index)
# dftmp.drop(columns=['ind',"sts"]).to_excel("perov3.xlsx")

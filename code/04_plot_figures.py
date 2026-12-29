"""Generate Figures 1-4 and Supplementary Figures S1-S10.

Usage:
    python code/04_plot_figures.py
    python code/04_plot_figures.py 1 2 3 4
"""
from pathlib import Path
import argparse
import gc
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator, FuncFormatter
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
S1 = ROOT / 'results' / 'intermediate' / 'stage1'
S2 = ROOT / 'results' / 'intermediate' / 'stage2'
BOOK = ROOT / 'data' / 'stage1_cohort_data.xlsx'
GEO = ROOT / 'data' / 'geodata' / 'ne_50m_admin_0_countries.zip'

POLL = {'PM2.5': r'PM$_{2.5}$', 'NO2': r'NO$_{2}$', 'PM10': r'PM$_{10}$', 'NOx': r'NO$_x$'}
PM = POLL['PM2.5']
UN = 'µg/m³'
CI = 'CI_disadvantage'
METRICS = ('PWERS', 'D', 'R', 'SII', 'RII', CI)
MET = dict(zip(METRICS, ('PWERS', 'D', 'R', 'SII', 'RII', r'CI$_{\mathrm{disadvantage}}$')))
POL = ['observed', 'IT1', 'IT2', 'IT3', 'IT4', 'AQG5_cap']
POL_LABEL = ['Obs.', 'IT-1\n35', 'IT-2\n25', 'IT-3\n15', 'IT-4\n10', 'AQG\n5']
REG = {
    'South Asia': '#B63E36', 'East Asia': '#2A6390', 'Central Asia': '#6C558F',
    'Western Asia': '#2A7B6F', 'Southeast Asia': '#CF8346', 'Oceania': '#6E7B85',
}
INK, DARK, BLUE, RED, TEAL, ORANGE = '#121212', '#235784', '#1F4E78', '#B63E36', '#2A7B6F', '#9E6B25'
GREY, GRID, INNER, OUTER, SOFT = '#445462', '#EAEEF2', '#66A6A2', '#C6DEDE', '#F3F7F8'
SEQ = [BLUE, RED, TEAL, ORANGE]

FONT = 'Times New Roman'
try:
    mpl.font_manager.findfont(FONT, fallback_to_default=False)
except ValueError:
    FONT = 'DejaVu Serif'

mpl.rcParams.update({
    'font.family': 'serif', 'font.serif': [FONT], 'mathtext.fallback': None,
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
    'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold', 'font.size': 8.2,
    'axes.labelsize': 8.4, 'axes.titlesize': 9, 'xtick.labelsize': 7.8, 'ytick.labelsize': 7.8,
    'axes.linewidth': .65, 'axes.edgecolor': '#1A1A1A', 'axes.axisbelow': True, 'axes.labelcolor': INK,
    'axes.spines.right': False, 'axes.spines.top': False, 'text.color': INK, 'xtick.color': INK,
    'ytick.color': INK, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.width': .52,
    'ytick.major.width': .52, 'xtick.major.pad': 2.2, 'ytick.major.pad': 2.2,
    'legend.frameon': False, 'legend.fontsize': 8, 'legend.handlelength': 2, 'legend.handletextpad': .55,
    'legend.columnspacing': 1.5, 'lines.solid_capstyle': 'round', 'pdf.fonttype': 42,
    'svg.fonttype': 'path', 'savefig.facecolor': 'white',
})


def read(p):
    return pd.read_csv(p)


def canvas(h=8, w=7.75):
    return plt.figure(figsize=(w, h), dpi=160, facecolor='white')


def label(f, x, t, s, size=8.3, bold=False, color=INK, ha='left', **kw):
    return f.text(x, 1 - t, s, fontsize=size, weight='bold' if bold else 'normal',
                  color=color, va='center', ha=ha, **kw)


def rect(f, x, t, w, h, fc, ec='none', lw=.6, z=0):
    f.add_artist(patches.Rectangle((x, 1 - t - h), w, h, transform=f.transFigure,
                                   facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def axis(f, x, t, w, h, grid='y'):
    a = f.add_axes((x, 1 - t - h, w, h))
    if grid:
        a.grid(axis=grid, color=GRID, lw=.42, ls=':')
    a.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    return a


def line(color, ls='-', marker=None, lw=1.5):
    return Line2D([], [], ls=ls, color=color, marker=marker, ms=3.9, lw=lw)


def patch(c):
    return patches.Patch(fc=c, ec='none')


def legend(f, t, items, n=None, sz=8.3, x=.5, **kw):
    return f.legend([it[0] for it in items], [it[1] for it in items], ncol=n or len(items),
                    fontsize=sz, loc='center', bbox_to_anchor=(x, 1 - t), borderaxespad=0, borderpad=0, **kw)


def yearax(a, small=False):
    ticks = [2010, 2013, 2016, 2019] if small else [2010, 2012, 2014, 2016, 2019]
    a.set_xticks(ticks)
    a.set_xlim(2009.65, 2019.35)


def zero(a, val=0):
    if a.get_ylim()[0] < val < a.get_ylim()[1]:
        a.axhline(val, zorder=1, lw=.65, c='#718896', ls=(0, (3, 3)))


def texnum(v):
    return ('%.3g' % v).replace('-', '−').replace('e−0', 'e−')


def pval(p):
    return 'P unavailable' if pd.isna(p) else 'P < 0.001' if p < .001 else f'P = {p:.3f}'


def style_ticks(f, name):
    for i, a in enumerate(f.axes):
        if not a.axison or not a.get_visible() or str(a.get_gid()).startswith('inset-'):
            continue
        for spine in a.spines.values():
            if spine.get_visible():
                spine.set_color('#1A1A1A')
                spine.set_linewidth(.65)
        a.minorticks_on()
        a.tick_params(which='major', length=3.2, width=.65, color='#1A1A1A')
        a.tick_params(which='minor', length=1.7, width=.45, color='#1A1A1A')
        for j, ax in enumerate((a.xaxis, a.yaxis)):
            cat = (
                (j == 1 and name in ('FIG 1', 'Fig S4'))
                or (j == 0 and (a.get_gid() in ('policy-profile', 'paired-slope', 'economies-p85')
                                or name == 'Fig S8' or (name == 'Fig S10' and i >= 3)))
            )
            t = np.unique(ax.get_majorticklocs())
            if cat or len(t) < 2:
                ax.set_minor_locator(mpl.ticker.NullLocator())
                continue
            vals = np.sqrt(t[:-1] * t[1:]) if ax.get_scale() == 'log' else (t[:-1] + t[1:]) / 2
            if np.min(t) >= 2000 and np.max(t) < 2050:
                vals = np.setdiff1d(np.arange(int(t.min()), int(t.max())), t)
                if not len(vals):
                    vals = (t[:-1] + t[1:]) / 2
            ax.set_minor_locator(mpl.ticker.FixedLocator(vals))
            ax.set_minor_formatter(mpl.ticker.NullFormatter())


def save_figure(f, name):
    print(f'Saving {name}...', flush=True)
    style_ticks(f, name)
    base = OUT / name
    f.savefig(base.with_suffix('.pdf'), dpi=600)
    f.savefig(base.with_suffix('.png'), dpi=600, pil_kwargs={'compress_level': 4})
    plt.close(f)
    with Image.open(base.with_suffix('.png')) as im:
        img = im.convert('RGB')
        img.save(base.with_suffix('.jpg'), quality=97, subsampling=0, dpi=(600, 600))


def fig1():
    # Counts before eligibility are from the PRISMA selection record.
    studies=pd.read_excel(BOOK,sheet_name='Studies')
    eff=pd.read_excel(BOOK,sheet_name='Contrasts')
    assert studies.pmid.nunique()==len(studies)==27
    assert 2886+7085+11998==21969 and 21969-14066==7903 and 7903-7793+2==112
    assert sum([21,19,6,11,15,12,1])==85 and 112-85==len(studies)
    yes=lambda col:eff[col].astype(str).str.lower().isin(['true','1','1.0','yes','y'])
    primary=yes('primary_model')
    quant=primary|yes('subtype_model')|yes('clustered_model')|eff.contrast_id.eq(62)
    nq,na=eff[quant].pmid.nunique(),eff[primary].pmid.nunique()
    assert (nq,na)==(24,16)
    f=canvas(11.8,14.45)
    navy='#235784'
    rule='#334155'
    def text(x,t,s,size=10.1,bold=False,color=INK,ha='center',**kw):
        return label(f,x,t,s,size,bold,color,ha,linespacing=1.12,**kw)
    def panel(x,t,key):
        text(x+.010,t,key,13,True,'#000000')
    def box(x,t,w,h,fc='white',ec=rule,lw=.75,radius=0,ls='-'):
        f.add_artist(patches.FancyBboxPatch((x,1-t-h),w,h,boxstyle=f'round,pad=0,rounding_size={radius}',
            transform=f.transFigure,facecolor=fc,edgecolor=ec,linestyle=ls,lw=lw,zorder=1))
    def connect(x,t,u,v,c=rule,end=True):
        f.add_artist(patches.FancyArrowPatch((x,1-t),(u,1-v),transform=f.transFigure,
            arrowstyle='-|>' if end else '-',mutation_scale=9,lw=.75,color=c,shrinkA=0,shrinkB=0,zorder=2))
    panel(.015,.028,'A')
    panel(.406,.028,'B')
    panel(.015,.611,'C')
    for start,bottom,tint,solid,title in [
        (.013,.330,'#F4F8FB','#235784','STAGE 1    Burden of Proof synthesis'),
        (.355,.587,'#F3FAF7','#1E6B5C','STAGE 2    Regional inequality & policy targets')]:
        box(.047,start,.337,bottom-start,tint,solid,.75,.011,(0,(4,3)))
        rect(f,.047,start,.337,.033,solid,solid,.6,2)
        text(.2155,start+.0165,title,11.2,True,'white')
    def card(t,heading,body,green=False):
        import re
        assert len(re.findall(r"[\w.₀-₉]+(?:[–-][\w.₀-₉]+)*",heading+' '+body))<=12,body
        box(.061,t,.309,.052,'white','#9DC7B9' if green else '#A5BDD2',.75,.009)
        text(.2155,t+.017,heading,10.8,True,'#105C4F' if green else navy)
        text(.2155,t+.036,body.replace("PM₂.₅",PM),9.95)
    card(.057,'Literature identification',f'3 databases + 3 seed reviews (n = {len(studies)})')
    card(.127,'Data extraction & cohort selection','One primary estimate per independent cohort')
    card(.197,'Two-step MR-BRT spline fitting','Adaptive trimming, CovFinder & ML random slope')
    card(.267,'Evidence grading & dual UIs','Mean RR, BPRF, ROS, stars & 95% UIs (± heterogeneity)')
    card(.399,'Parallel risk-function translation','PM₂.₅ mean RR & BPRF across 62 economies (2010–2019)',True)
    card(.469,'Inequality & WHO targets','PWERS, D, R, SII, RII, CI · IT-1 to AQG',True)
    for t,u in [(.109,.127),(.179,.197),(.249,.267),(.319,.355),(.451,.469),(.521,.539)]:
        connect(.2155,t,.2155,u)
    rect(f,.056,.539,.319,.036,'#0D5646','#0D5646',.65,2)
    text(.2155,.557,'Integrated evidence-strength and risk-equity assessment',10.15,True,'white')
    def node(x,t,w,h,txt,sz=10.15):
        box(x,t,w,h)
        text(x+w/2,t+h/2,txt,sz)
    for x,w,title in [(.441,.355,'Databases and registers'),(.816,.169,'Seed reviews')]:
        box(x,.013,w,.033,'#E0A93B')
        text(x+w/2,.0295,title,11.15,True)
    for t,end,title in [(.057,.158,'Identification'),(.181,.495,'Screening'),(.519,.587,'Included')]:
        box(.406,t,.023,end-t,'#DAEAF6','#91B5D1',.72,.006)
        text(.4175,(t+end)/2,title,9.95,True,navy,rotation=90)
    node(.441,.057,.166,.101,'Records identified (n = 21,969)\nPubMed 2,886\nEmbase 7,085\nWeb of Science 11,998')
    node(.630,.057,.166,.101,'Duplicates removed\nn = 14,066')
    node(.816,.057,.169,.101,'Primary reviews (n = 3)\nHamra 2014, Hamra 2015\nand Feng 2025')
    node(.441,.181,.166,.056,'Records screened\nn = 7,903')
    node(.630,.181,.166,.056,'Excluded by title or abstract\nn = 7,793')
    node(.816,.181,.169,.056,'Records from reference lists\nn = 33')
    node(.441,.260,.166,.067,'Reports sought for retrieval\nn = 110')
    node(.816,.260,.169,.067,'Additional full texts (n = 2)\nAlready captured, ineligible\nor deferred (n = 31)')
    node(.441,.383,.166,.112,'Full texts assessed\nfor eligibility\nn = 112',10.6)
    box(.630,.356,.355,.139)
    text(.646,.372,'Reports excluded (n = 85)',10.35,True,ha='left')
    text(.646,.434,'No usable estimate or uncertainty interval (n = 21)\nOther outcome, prognosis or survival (n = 19)\nNo eligible long-term outdoor exposure (n = 6)\nIneligible design or report type (n = 11)\nMechanistic, molecular or clinical phenotype study (n = 15)\nSecondary or deferred evidence (n = 12)\nBackground information only (n = 1)',9.55,ha='left')
    box(.441,.519,.544,.068,'#E8F2FA',navy,.75)
    text(.713,.535,f'Included reports (n = {len(studies)})',11.3,True,navy)
    text(.713,.553,f'Quantitative synthesis (n = {nq})     •     Primary models (n = {na})     •     Secondary analyses (n = {nq-na})',10.25)
    text(.713,.571,f'Qualitative synthesis only (n = {len(studies)-nq})',10.25)
    for t,u in [(.158,.181),(.237,.260),(.327,.383),(.495,.519)]:connect(.524,t,.524,u)
    for t in (.1075,.209,.439):connect(.607,t,.630,t)
    for t,u in [(.158,.181),(.237,.260)]:connect(.9005,t,.9005,u,'#865919')
    connect(.9005,.327,.9005,.342,'#865919',False)
    connect(.9005,.342,.524,.342,'#865919')
    # Counts cover all reports. The second axis uses the 14 distinct primary families.
    regions=[('North America','#235784',['United States','Canada']),
        ('Europe','#6C558F',['United Kingdom','Multicountry Europe','Denmark','Netherlands','Poland']),
        ('Asia-Pacific','#1E6B5C',['Republic of Korea','Mainland China','Taiwan, China','Australia']),
        ('','#89949A',['Central, South, SE & W. Asia'])]
    colours={reg:col for reg,col,_ in regions}
    sites=studies.country_en.replace({'Multinational (Europe)':'Multicountry Europe'})
    rows=[(place,int(sites.eq(place).sum()),c) for _,c,group in regions for place in group]
    assert len(rows)==12 and sum(r[1] for r in rows)==27 and rows[-1][1]==0
    left=axis(f,.142,.614,.219,.285,'x')
    right=axis(f,.570,.614,.409,.285,'x')
    left.set_gid('included-reports')
    right.set_gid('primary-families')
    for ax in (left,right):
        ax.tick_params(labelsize=9.75)
        ax.tick_params(axis='y',length=0,pad=5)
    left.barh(range(len(rows)),[r[1] for r in rows],height=.56,color=[r[2] for r in rows],edgecolor='none')
    left.set_yticks(range(12),[r[0] for r in rows])
    left.set_ylim(11.6,-.6)
    left.set_xticks(range(0,9,2))
    left.set_xlim(0,8)
    left.set_xlabel('Included reports (n)',fontsize=10.9,labelpad=4)
    obs=read(S1/'PM25_observations.csv')
    obs['midpoint']=(obs.a+obs.b)/2
    obs=obs.sort_values('midpoint').reset_index(drop=True)
    family=['HIMS_AU','CNBSS','UKB','CPSII','AHSMOG','NHS','EURO_CONSORTIA','NIH_AARP','MEC',
            'MJ_TW','KNHIS','NLCS','CKB','BEIJING']
    names=['HIMS, Australia','CNBSS, Canada','UK Biobank, UK','CPS-II, USA','AHSMOG, USA','NHS, USA',
           'European consortia, Europe','NIH–AARP, USA','MEC, USA','MJ Health, Taiwan','NHIS, Republic of Korea',
           'NLCS, Netherlands','CKB, China','Beijing Screening, China']
    labels=dict(zip(['FAM_'+k for k in family],names))
    assert set(obs.cohort_family_id)==set(labels) and len(obs)==14 and (obs.inlier==obs.weight.ge(.5)).all()
    assert set(obs.contrast_id)==set(eff.loc[primary&eff.pollutant.eq('PM2.5'),'contrast_id'])
    assert np.all(obs.b>obs.a) and obs.midpoint.is_monotonic_increasing
    right.set_yticks(range(15),[labels[k] for k in obs.cohort_family_id]+['WHO Asia–Pacific panel (62 economies, 2019)'])
    right.tick_params(axis='y',labelsize=9.45)
    right.get_yticklabels()[-1].set_fontweight('bold')
    right.set_ylim(14.63,-.63)
    right.set_xlim(0,81)
    right.set_xticks(np.arange(0,81,10))
    right.set_xlabel(PM+' concentration (µg/m³)',fontsize=10.9,labelpad=4)
    model=read(S1/'main_summary.csv').set_index('pollutant').loc['PM2.5']
    for x0 in (model.p15,model.p85):
        right.axvline(x0,color='#334155',lw=.85,ls=(0,(4,3)),zorder=1)
    for i,row in obs.iterrows():
        if i%2==0:right.axhspan(i-.5,i+.5,fc='#F8FAFC',ec='none',zorder=-2)
        c=colours[row.region]
        right.plot([row.a,row.b],[i,i],lw=1.6,color=c,marker='|',ms=6,mew=1.1,zorder=2,gid='exposure-'+str(i))
        if row.inlier:right.plot(row.midpoint,i,ls='',marker='s',ms=5,mfc=c,mec='white',mew=.5,zorder=3)
        else:right.plot(row.midpoint,i,ls='',marker='x',ms=6,color='#A61C1C',mew=1.5,zorder=4)
    year=read(S2/'panel.csv').query('year==2019')
    assert len(year)==year.iso3.nunique()==62 and year.pm25.notna().all()
    lo,p10,p90,hi=np.percentile(year.pm25,[0,10,90,100])
    mu=np.average(year.pm25,weights=year.population)
    right.axhline(13.5,color='#768391',lw=.55)
    right.plot([lo,hi],[14]*2,lw=.85,color='#141414',marker='|',ms=6)
    right.plot([p10,p90],[14]*2,lw=3.2,color='#516678',solid_capstyle='butt')
    right.plot(mu,14,marker='D',ms=6.4,mec='white',mew=.6,mfc='black',ls='')
    legend(f,.977,[(patch(c),reg.replace('-','–')) for reg,c,_ in regions if reg]+[
        (Line2D([],[],ls='none',marker='x',color='#A61C1C',mew=1.45),'Trimmed contrast'),
        (line('#334155','--',lw=.9),'p15 / p85 bounds'),
        (Line2D([],[],color='#516678',marker='D',mfc='black',mec='white',lw=2.8),'P10–P90 and population-weighted mean')],
        sz=10.2,columnspacing=1.8,handlelength=1.8)
    cap=(f'Study design and exposure support. (A) Two-step meta-regression linked mean relative risk (RR) and the Burden of Proof risk function (BPRF) to regional inequality and WHO targets. '
         f'(B) Of {len(studies)} reports, {nq} contributed quantitative estimates and {na} entered at least one primary model. '
         f'(C) Left, report counts across pollutants. Right, PM₂.₅ contrasts in {len(obs)} independent cohort families, ordered by midpoint. Caps mark contrast endpoints, squares mark midpoints and a cross identifies the trimmed contrast. Vertical lines bound the scoring range ({model.p15:.3f}–{model.p85:.3f} µg/m³). '
         f'The final row shows the 2019 range across {len(year)} economies ({lo:.2f}–{hi:.2f}), unweighted 10th–90th percentiles ({p10:.2f}–{p90:.2f}) and population-weighted mean ({mu:.2f} µg/m³).')
    return f,cap


def bands(f,t,trimmed=False):
    items=[
        (line('#0B5D57',lw=2.1),'Mean RR'),(line('#C22B2F',lw=1.95),'BPRF'),
        (patches.Patch(fc=mpl.colors.to_rgba('#66A6A2',.38),ec='#66A6A2',lw=.45),'95% UI without heterogeneity'),
        (patches.Patch(fc=mpl.colors.to_rgba('#C6DEDE',.36),ec='#C6DEDE',lw=.35),'95% UI with heterogeneity'),
        (Line2D([],[],lw=.75,color=mpl.colors.to_rgba('#475569',.35),marker='o',ms=7,mec='#1E293B',
                mew=.75,mfc=mpl.colors.to_rgba('#3B5B78',.48)),'Inlier contrast & chord')]
    if trimmed:
        items.append((Line2D([],[],ls='none',marker='x',ms=7.2,color='#A61C1C',mew=1.45),'Trimmed outlier (×)'))
    items.append((line('#334155',(0,(4,3)),lw=.9),'p15 / p85 bounds'))
    return legend(f,t,items,sz=10.65 if trimmed else 11.15,handlelength=1.85,columnspacing=1.44,handletextpad=.55)

def _bop_num(v):
    return ('%.3f'%v).replace('-','−')

def _bop_tick(v,pos=None):
    lab=f'{v:.3f}'.rstrip('0')
    return lab+'0' if lab.endswith('.') else lab

def _bop_axis(a):
    for side in ['bottom','left']:
        a.spines[side].set_color('#1A1A1A')
        a.spines[side].set_linewidth(.65)
    a.tick_params(length=3.5,pad=3.4,width=.65,color='#1A1A1A',labelsize=10.4)
    a.xaxis.label.set_fontsize(11.3)
    a.yaxis.label.set_fontsize(11.3)

def _bop_data(row):
    g=read(S1/row.grid_file).sort_values('x')
    obs=read(S1/row.grid_file.replace('_grid.csv','_observations.csv')).sort_values('se')
    assert len(obs)==row.n and set(map(int,row.contrast_ids.split('|')))==set(obs.contrast_id)
    assert (obs.se>0).all() and obs.a.min()>=row.x_ref-1e-9 and obs.b.max()<=g.x.max()+1e-9
    anchor=g.loc[np.isclose(g.x,row.x_ref,rtol=0,atol=1e-10)]
    assert len(anchor)==1 and np.allclose(anchor[['mean_rr','bprf']],1)
    # Place each reported log contrast on the fitted risk scale at its lower midpoint.
    anchor_rr=np.interp(obs.a,g.x,g.mean_rr)
    precision=1/obs.se**2
    span=precision.max()-precision.min()
    areas=28+167*((precision-precision.min())/span)**.62 if span else 100.
    obs=obs.assign(anchor_rr=anchor_rr,anchored_rr=anchor_rr*np.exp(obs.y),area=areas,
                   total_sd=np.sqrt(obs.se**2+row.gamma*obs.signal**2))
    assert obs.area.between(28,195).all() and (obs.total_sd>=obs.se).all()
    assert np.array_equal(obs.weight>=.5,obs.inlier.astype(str).str.lower().isin(['true','1','1.0']))
    return g,obs

def _bop_dots(ax,obs,x,y):
    keep=obs.weight.ge(.5)
    ax.scatter(obs.loc[keep,x],obs.loc[keep,y],s=obs.area[keep],zorder=4,marker='o',
               facecolors=mpl.colors.to_rgba('#3B5B78',.48),edgecolors='#1E293B',linewidths=.75,
               clip_on=(y!='total_sd'))  # Allow the rim of a high-precision circle to clear the zero line.
    if (~keep).any():
        ax.scatter(obs.loc[~keep,x],obs.loc[~keep,y],s=52,zorder=6,marker='x',color='#A61C1C',linewidths=1.45)

def _bop_curve(a,row,g,obs,primary=False,compact=False):
    _bop_axis(a)
    lo=row.x_ref
    right=max(row.max_x,row.p85,obs.b.max())
    axis_end=right+(.072 if compact else .057)*(right-lo)
    g=g[(g.x>=lo-1e-9)&(g.x<=axis_end+1e-9)]
    assert len(g)>10 and g.x.min()<=row.p15<=row.p85<=g.x.max()+1e-8
    for key,tint,opacity,width in [('with','#C6DEDE',.36,.35),('no','#66A6A2',.38,.45)]:
        low,high=g['ui_'+key+'_het_low'],g['ui_'+key+'_het_high']
        a.fill_between(g.x,low,high,facecolor=tint,alpha=opacity,edgecolor='none')
        for bound in (low,high):
            a.plot(g.x,bound,color=tint,alpha=.85,lw=width,zorder=2)
    for item in obs.itertuples():
        a.plot([item.a,item.b],[item.anchor_rr,item.anchored_rr],color='#475569',lw=.75,alpha=.35,zorder=3,gid='chord')
    a.plot(g.x,g.mean_rr,color='#0B5D57',lw=2.1,zorder=5)
    a.plot(g.x,g.bprf,color='#C22B2F',lw=1.95,zorder=6)
    _bop_dots(a,obs,'b','anchored_rr')
    a.set_xlim(lo,axis_end)
    a.xaxis.set_major_locator(MaxNLocator(6,min_n_ticks=4,integer=True,steps=[1,1.5,2,2.5,4,5,10]))
    a.set_yscale('log')
    amin=np.log(min(g.ui_with_het_low.min(),obs.anchored_rr.min(),1.))
    amax=np.log(max(g.ui_with_het_high.max(),obs.anchored_rr.max(),1.))
    h=a.get_position().height*a.figure.get_figheight()*72.
    top=max(.055,7.5/h)
    bottom=max(.067,9./h)
    span=(amax-amin)/(1.-top-bottom)
    ymin,ymax=np.exp([amin-bottom*span,amax+top*span])
    if ymax/ymin<2.6:
        possible=np.arange(.5,2.8,.1).round(2)
    else:
        possible=np.array([.2,.25,.3,.4,.5,.6,.7,.8,1.,1.25,1.5,2,2.5,3,4,5,6,8,10,12,15,20,25,30,40,50,75,100])
    target=np.geomspace(ymin*1.01,np.exp(amax+.047*span),6 if compact else 8)
    ticks={1.}
    for v in sorted(target,key=lambda q:-abs(np.log(q))):
        tick=possible[np.argmin(abs(np.log(possible/v)))]
        if ymin<=tick<=ymax and min(abs(np.log(tick/other)) for other in ticks)*h/span>=21:
            ticks.add(tick)
    if compact and np.exp(amax)>20:
        ticks={x for x in (.5,1.,2.,5.,10.,20.,40.) if ymin<=x<=ymax}
    if compact and 1.9<np.exp(amax)<2.5:
        ticks={x for x in (.8,1.,1.25,1.5,2.) if ymin<=x<=ymax}
    if primary and .85<np.exp(amin)<.95:
        ticks={x for x in (.9,1.,1.2,1.4,1.6) if ymin<=x<=ymax}
    a.set_yticks(sorted(ticks))
    a.yaxis.set_major_formatter(FuncFormatter(_bop_tick))
    a.set_ylim(ymin,ymax)
    a.yaxis.set_minor_locator(mpl.ticker.FixedLocator(np.sqrt(np.sort(list(ticks))[:-1]*np.sort(list(ticks))[1:])))
    a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    for x in (row.p15,row.p85):
        a.axvline(x,c='#334155',lw=.9,ls=(0,(4,3)),zorder=2.5)
    a.axhline(1,c='#475569',ls=':',lw=.9,zorder=2.5)
    a.set_ylabel('Relative risk',labelpad=5)
    if compact:
        a.tick_params(labelsize=9.35,length=3,pad=2.6)
        a.yaxis.label.set_fontsize(9.7)

def _bop_funnel(b,row,obs):
    _bop_axis(b)
    y=obs.total_sd.max()*1.11
    x=max(1.96*y*1.045,np.abs(obs.residual).max()*1.25)
    b.set_facecolor('#DCE6EC')
    b.fill([-1.96*y,0,1.96*y],[y,0,y],fc='#FFFFFF',ec='none',zorder=.2)
    b.plot([-1.96*y,0,1.96*y],[y,0,y],color='#475569',lw=.75,ls=(0,(3,2)))
    b.axvline(0,color='#475569',lw=.86,ls='--')
    b.grid(axis='y',ls=':',lw=.58,color='#94A3B8',alpha=.57)
    b.set_xlim(-x,x)
    b.set_ylim(y,0)
    _bop_dots(b,obs,'residual','total_sd')
    b.set_ylabel('Total s.d.',labelpad=4)
    b.xaxis.set_major_locator(MaxNLocator(4,symmetric=True,min_n_ticks=3))
    b.yaxis.set_major_locator(MaxNLocator(5,min_n_ticks=4,steps=[1,2,3,4,5,6,8,10]))
    b.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.2f'))
    b.set_xlabel('Log RR residual',labelpad=5)

def fig2():
    d=read(S1/'main_summary.csv').set_index('pollutant',drop=False)
    f=canvas(h=8.8,w=13.6)
    bands(f,.963,trimmed=True)
    stats=[]
    for i,k in enumerate(['PM2.5','NO2','PM10','NOx']):
        row=d.loc[k]
        assert row.method=='ML'
        g,obs=_bop_data(row)
        left=.055+.492*(i%2)
        t=.067+.447*(i//2)
        a=axis(f,left,t,.264,.331,None)
        b=axis(f,left+.323,t,.116,.331,None)
        a.set_gid('curve-'+k)
        b.set_gid('funnel-'+k)
        _bop_curve(a,row,g,obs,primary=True)
        label(f,left,t-.033,'ABCD'[i]+'   '+POLL[k],13,True,'#000000')
        a.set_xlabel(POLL[k]+' ('+UN+')',labelpad=5)
        _bop_funnel(b,row,obs)
        egger='not estimable' if pd.isna(row.egger_p) else f'{row.egger_p:.3f}'
        chem=['PM₂.₅','NO₂','PM₁₀','NOₓ'][i]
        stats.append(f"({'ABCD'[i]}) {chem}, G={int(row.G)}, γ={row.gamma:.3f}, {row.p15:.3f}–{row.p85:.3f} µg/m³, "
                     f"RR {row.mean_rr:.3f} ({row.ui_no_het_low:.3f}–{row.ui_no_het_high:.3f}, "
                     f"{row.ui_with_het_low:.3f}–{row.ui_with_het_high:.3f}), BPRF {row.bprf:.3f}/{row.average_bprf:.3f}, "
                     f"ROS {_bop_num(row.ros)}, {int(row.stars)} stars, Egger P {egger}.")
    cap=('Exposure–response curves and modified funnel plots. Relative risk (RR, log scale) equals 1 at '
         +f"{d.at['PM2.5','x_ref']:g} µg/m³ for particles and {d.at['NO2','x_ref']:g} µg/m³ for nitrogen pollutants. "
         'Chords join each fitted reference RR to that RR multiplied by the observed ratio. Circle area scales with inverse variance. '
         'Crosses denote weights below 0.5. Cones span ±1.96 total standard deviations, including heterogeneity. '
         'Egger tests require at least three inliers. G counts families and γ denotes random-slope variance. Values give p15–p85, RR at p85 (95% uncertainty '
         'intervals [UI] without and with heterogeneity), Burden of Proof risk function (BPRF at p85/range geometric mean) '
         'and risk–outcome score (ROS). ')
    return f,cap+' '.join(stats)

def strata(sid):
    dat=read(S1/'sensitivity.csv')
    keys={1:['adeno','adeno with Moon male current smokers'],2:['squamous','small','large','other','nsclc'],
          3:['Asia-Pacific','Europe','North America']}[sid]
    group=dat[dat.analysis.isin(['Region'] if sid==3 else ['Histologic subtype','Histologic subtype stratum'])&dat.scenario.isin(keys)]
    lookup={'adeno':'Adenocarcinoma','squamous':'Squamous cell','small':'Small cell','large':'Large cell',
            'other':'Other','nsclc':'Non-small cell','adeno with Moon male current smokers':'Adenocarcinoma with Moon stratum',
            'Asia-Pacific':'Asia–Pacific','Europe':'Europe','North America':'North America'}
    fits={(r.scenario,r.pollutant):r for _,r in group.iterrows()}
    assert len(fits)==len(group) and group.status.isin(['OK','NE']).all()
    compact=(sid==3)
    w=14.2
    h={1:7.85,2:8.65,3:9.1}[sid]
    f=canvas(h=h,w=w)
    def rule(top,lw):
        f.add_artist(Line2D([.032,.975],[1-top/h]*2,color='#2D4146',lw=lw,transform=f.transFigure))
    offset=.17
    step=.263 if compact else .332
    label(f,.015,(offset+step/2)/h,'A',13,True,'#000000')
    end=offset+step*(len(keys)+1)
    rule(offset,1.12)
    rule(offset+step,.62)
    rule(end,1.12)
    for i,key in enumerate([None]+keys):
        top=(offset+step*(i+.5))/h
        label(f,.048,top,'Region' if not key and compact else 'Histology' if not key else lookup[key],10.65,not key)
        for j,k in enumerate(POLL):
            row=fits.get((key,k))
            ok=row is not None and row.status=='OK'
            value=POLL[k] if i==0 else ('–' if row is None else str(int(row.G)))
            label(f,.44+j*.155,top,value,10.75,not i or ok,
                  '#0B5D57' if ok else (INK if i==0 else GREY),'center')
    bands(f,1-.29/h)
    cells=[(key,k) for key in keys for k in POLL if (key,k) in fits and fits[key,k].status=='OK']
    assert len(cells)==(8 if compact else 2)
    start=end+.533
    rowht=(h-start-.32)/2
    values=[]
    for i,(key,k) in enumerate(cells):
        row=fits[key,k]
        x=.052+.244*(i%4) if compact else .063+.496*i
        y=start+rowht*(i//4) if compact else start
        width=.199 if compact else .415
        name='adenocarcinoma' if 'Moon' in key else (lookup[key] if compact else lookup[key].lower())
        g,obs=_bop_data(row)
        assert obs.weight.ge(.5).all()
        a=axis(f,x,y/h,width,(rowht-.895)/h if compact else (h-y-1.22)/h,None)
        _bop_curve(a,row,g,obs,compact=compact)
        letter=chr(66+i)
        label(f,x,(y-.222)/h,letter,13,True,'#000000')
        a.set_xlabel(POLL[k]+' ('+UN+')',fontsize=10.25 if compact else 11.6,labelpad=3.6 if compact else 6)
        stars=f'{int(row.stars)} '+('star' if row.stars==1 else 'stars')
        values.append(f"({letter}) {['PM₂.₅','NO₂','PM₁₀','NOₓ'][list(POLL).index(k)]}, {name}, {int(row.G)}, {row.mean_rr:.3f}, {row.average_bprf:.3f}, {_bop_num(row.ros)}, {stars}.")
    cap={1:'Adenocarcinoma. The expanded PM₁₀ analysis includes male current smokers from Moon et al. Dashes indicate inapplicable comparisons.',
         2:'Other histological subtypes. Only PM₂.₅ models for squamous cell and small cell carcinoma met the family threshold.',
         3:'Regional estimates. Only one Asia–Pacific family contributed PM₁₀ data, so no curve was fitted.'}[sid]
    cap+=' (A) Independent cohort families. Bold counts indicate fitted models with at least '+('two' if compact else 'three')+' families. '
    cap+=('Chords join each fitted reference relative risk (RR) to that RR multiplied by the observed ratio. Circle area scales with inverse variance. '
          'Shading shows 95% uncertainty intervals (UI) on logarithmic RR axes. Vertical lines mark the 15th and 85th percentiles (p15, p85). '
          'Values give family count, RR at p85, geometric mean Burden of Proof risk function (BPRF) over p15–p85, risk–outcome score and rating. ')
    return f,cap+' '.join(values)

def short_family(k):
    return {'EURO_CONSORTIA':'European consortia','MJ_TW':'MJ, Taiwan','HIMS_AU':'HIMS','KNHIS':'Korean NHIS',
            'BEIJING':'Beijing','UKB':'UK Biobank','NIH_AARP':'NIH–AARP','CPSII':'CPS-II'}.get(k[4:],k[4:].replace('_',' '))
def figS4():
    dat=read(S1/'sensitivity.csv')
    d=read(S1/'main_summary.csv').set_index('pollutant')
    f=canvas(8.25,13.65)
    legend(f,.036,[(Line2D([],[],ls='none',marker='o',ms=7,mec='#1A1A1A',mew=.8,mfc=mpl.colors.to_rgba('#334155',.5)),'Refit'),(line('#343434','--'),'Main model'),(line(INK,lw=3),'95% UI (without heterogeneity)'),(line(INK,lw=1.1),'95% UI (with heterogeneity)')],sz=10.85)
    estimates=[]
    for j,k in enumerate(POLL):
        sub=dat[dat.analysis.eq('Leave-one-family-out')&dat.pollutant.eq(k)].copy()
        assert sub.status.isin(['OK','NE']).all() and len(sub)==d.loc[k].G
        sub['family']=sub.scenario.map(short_family)
        s=sub.sort_values('family')
        if k=='NOx':
            assert len(s)==2 and s.status.eq('NE').all() and s.G.eq(1).all()
            continue
        assert s.status.eq('OK').all()
        x,t,hh=[(.017,.103,.767),(.511,.103,.353),(.511,.643,.227)][j]
        c=['#2A6390','#2A7B6F','#6C558F'][j]
        label(f,x,t,'ABC'[j]+'   '+POLL[k],13,True,'#000000')
        a=axis(f,x+.119,t+.036,.336,hh,'x')
        a.grid(axis='x',color='#EDF2F7',lw=.45)
        y=np.arange(len(s))
        a.axvline(d.loc[k].mean_rr,color='#343434',lw=1,ls='--')
        a.axvline(1,color=GREY,lw=.7)
        a.hlines(y,s.ui_with_het_low,s.ui_with_het_high,colors=c,lw=1.25)
        a.hlines(y,s.ui_no_het_low,s.ui_no_het_high,colors=c,lw=3.5)
        a.scatter(s.mean_rr,y,s=56,facecolor=mpl.colors.to_rgba(c,.50),
                  edgecolor=np.array(mpl.colors.to_rgb(c))*.50,lw=.80,zorder=3)
        a.set_ylim(len(s)-.45,-.55)
        a.set_yticks(y,s.family)
        a.tick_params(axis='y',length=0,labelsize=10.55,pad=6)
        a.tick_params(axis='x',labelsize=10.1,pad=3)
        a.spines['left'].set_visible(False)
        a.spines['bottom'].set_linewidth(.65)
        a.spines['bottom'].set_color('#1A1A1A')
        a.xaxis.set_major_locator(MaxNLocator(6))
        a.set_xlabel('Mean RR at p85',fontsize=11.25,labelpad=5)
        estimates.append('('+'ABC'[j]+') '+['PM₂.₅','NO₂','PM₁₀'][j]+', '+', '.join(f'{val:.3f}' for val in s.mean_rr)+'.')
    return f,('Leave-one-family-out estimates. Each row identifies the excluded cohort family. Points show mean relative risk (RR) at the 85th percentile (p85) of each refit. '
              'Thick and thin bars show 95% uncertainty intervals (UI) without and with heterogeneity. Dashed lines denote the main estimates and solid lines mark RR = 1. '
              'Refitted RRs in row order are as follows. '+' '.join(estimates)+' Each NOₓ omission left one of two families, precluding estimation of between-family heterogeneity.')

def figS5():
    dat=read(S1/'sensitivity.csv')
    d=read(S1/'main_summary.csv').set_index('pollutant')
    sel=dat[dat.analysis.isin(['Sensitivity','Cohort swap','Multi-report clustered'])]
    assert sel.status.eq('OK').all()
    keys=[(k,None) if k=='primary' else (k,key) for k in ('primary','Sensitivity','Cohort swap','Multi-report clustered')
          for key in ([None] if k=='primary' else sel.loc[sel.analysis.eq(k),'scenario'].unique().tolist())]
    names={'primary':'Primary fit','Sensitivity':'Model and data assumptions','Cohort swap':'Changes in contributing cohorts','Multi-report clustered':'All reports clustered by family'}
    f=canvas(9.65,13.65)
    label(f,.025,.032,'Specification',11.45,True,INK)
    r=.875/(len(keys)+len(names))
    for j,k in enumerate(POLL):
        label(f,.435+j*.156,.032,POLL[k],11.3,True,INK,'center')
    y=.052
    titles={'ELAPSE plus non-overlapping ESCAPE subset':'ELAPSE + disjoint ESCAPE subset',
        'Adequate control with Huang never smokers':'Smoking control + Huang never smokers',
        'Hypothetical Wang 35 to 65 ug/m3':'Wang, assumed 35–65 µg/m³',
        'Hypothetical Lee 19 to 30 ug/m3':'Lee, assumed 19–30 µg/m³',
        'REML + random-slope CovFinder screen':'Alt. REML + RS screen',
        'UKB Yang to Wang':'UK Biobank, Yang to Wang','UKB Yang to Liang':'UK Biobank, Yang to Liang'}
    prev=None
    for i,(kind,key) in enumerate(keys):
        if kind!=prev:
            rect(f,.016,y,.965,.00125,'#607A8A')
            rect(f,.016,y+.00125,.965,r-.00125,'#EFF4F7')
            label(f,.025,y+r/2,names[kind],10.8,True,'#122F45')
            prev=kind
            y+=r
        rect(f,.016,y,.965,r,'white')
        label(f,.025,y+r/2,titles.get(key,key) if key else 'Main model',10.2)
        for j,k in enumerate(POLL):
            x=.435+j*.156
            q=d.loc[[k]] if not key else sel[(sel.analysis==kind)&(sel.scenario==key)&(sel.pollutant==k)]
            val='–' if q.empty else 'NE' if q.iloc[0].status!='OK' else f'{q.iloc[0].mean_rr:.3f}'
            if val not in ['–','NE'] and key:
                change=q.iloc[0].mean_rr/d.loc[k].mean_rr-1
                color='#2A6390' if change<0 else '#CF8346'
                factor=min(abs(change)/.15,1)*.42
                bg=(1-factor)*np.ones(3)+factor*np.array(mpl.colors.to_rgb(color))
                rect(f,x-.077,y+.0005,.154,r-.001,bg)
            label(f,x,y+r/2,val,10.25,not key,INK if val not in ['–','NE'] else GREY,'center')
        y+=r
    cmap=LinearSegmentedColormap.from_list('relative',['#A6BDCF','white','#EBCBAF'])
    cax=axis(f,.40,.947,.37,.013,None)
    cb=f.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-15,15),cmap=cmap),cax=cax,orientation='horizontal',ticks=[-15,-7.5,0,7.5,15])
    cb.ax.set_xticklabels(['≤−15','−7.5','0','7.5','≥15'])
    cb.ax.tick_params(labelsize=9.55)
    cb.ax.set_ylabel('Change from main model (%)',rotation=0,va='center',ha='right',fontsize=10.65,labelpad=22)

    return f,('Sensitivity of mean relative risk (RR) at the model-specific 85th percentile (p85). '
              'Shading gives the percentage difference from the primary RR for the same pollutant. Dashes indicate inapplicable comparisons and NE indicates a non-estimable model. REML denotes restricted maximum likelihood, RS denotes random-slope Wald screening and ppb denotes parts per billion. '
              'The Wang and Lee contrasts are hypothetical scenarios with assumed endpoints. They are excluded from the primary models.')




def map_panels(f,year,key):
    """WGS84 outlines with a separate standard parallel for each map."""
    import geopandas as gpd
    from shapely.geometry import box
    from shapely.affinity import translate
    assert len(year)==year.iso3.nunique()==62 and np.isfinite(year[key]).all()
    values=year.set_index('iso3')[key].to_dict()
    geodata=gpd.read_file(GEO)[['ADM0_A3','geometry']].to_crs(4326)
    geodata['code']=geodata.ADM0_A3.replace({'PSX':'PSE'})
    # Include Kiribati's Kiritimati at 202.6° E. Shift shapes across the
    # date line before cropping, without changing polygon coordinates on land.
    across=geodata.copy()
    across.geometry=across.geometry.map(lambda g:translate(g,xoff=360))
    world=pd.concat([geodata,across],ignore_index=True)
    area=box(15,-56,218,62)
    world=world.loc[world.intersects(area)].copy()
    world.geometry=world.intersection(area)
    study=world[world.code.isin(values)].copy()
    assert set(study.code)==set(values)
    context=world[~world.code.isin(values)]
    cmap=LinearSegmentedColormap.from_list('ers_blues',['#F2F6FA','#C5D9EA','#6C9EC6','#255E91','#0B2C52'],N=512)
    norm=Normalize(min(values.values()),max(values.values()))
    colours={k:cmap(norm(v)) for k,v in values.items()}
    def ink(colour):
        y=np.dot(mpl.colors.to_rgb(colour),[.2126,.7152,.0722])
        return '#FFFFFF' if y<.48 else '#111820'
    def cut(frame,window):
        z=frame[frame.intersects(window)].copy()
        z.geometry=z.intersection(window)
        return z[z.geometry.type.isin(['Polygon','MultiPolygon'])]
    def draw(a,bounds,lat_c,small=False):
        xmin,ymin,xmax,ymax=bounds
        a.set_aspect(1./np.cos(np.deg2rad(lat_c)))
        a.set_xlim(xmin,xmax)
        a.set_ylim(ymin,ymax)
        a.set_facecolor('#F2F7FB')
        a.set_axisbelow(True)
        for sp in a.spines.values():
            sp.set_visible(True)
            sp.set_color('#1A1A1A' if not small else '#899BAD')
            sp.set_linewidth(.65)
        if small:
            a.set_xticks([])
            a.set_yticks([])
        else:
            a.set_xticks([40,80,120,160],['40°E','80°E','120°E','160°E'])
            a.set_yticks([-40,-20,0,20,40],['40°S','20°S','0°','20°N','40°N'])
            a.minorticks_on()
            a.tick_params(which='both',direction='out',labelsize=8.2,colors='#1A1A1A',
                          top=True,right=True,pad=2.4,length=3.2,width=.65)
            a.tick_params(which='minor',length=1.7,width=.45)
            a.grid(axis='both',linestyle=':',color='#C8D9E6',lw=.42)
        window=box(xmin-.15,ymin-.15,xmax+.15,ymax+.15)
        surround=cut(context,window)
        shown=cut(study,window)
        if not small:assert set(shown.code)==set(values)
        if len(surround):
            surround.plot(ax=a,aspect=None,fc='#EAECEE',ec='#CFD8DC',lw=.38,zorder=1)
        shown.plot(ax=a,aspect=None,color=[colours[i] for i in shown.code],
                   edgecolor='#FFFFFF',linewidth=.43,zorder=2)
        a.set_xlim(xmin,xmax)
        a.set_ylim(ymin,ymax)
        assert np.isclose(a.get_aspect(),1./np.cos(np.deg2rad(lat_c)))
        a.set_xlabel('')
        a.set_ylabel('')
        # Use the largest visible polygon per economy in the given frame.
        # Kiribati's anchor is in the Gilbert Islands on the main map and
        # Kiritimati on the Pacific enlargement.
        centres={}
        for code,group in shown.groupby('code'):
            pt=max((p for g in group.geometry for p in getattr(g,'geoms',[g])),key=lambda p:p.area).representative_point()
            centres[code]=(pt.x,pt.y)
        return centres
    def dot(a,z,k,size):
        c=colours[k]
        a.scatter(*z,s=size+12,fc='white',ec='none',zorder=5.5)
        a.scatter(*z,s=size,fc=(*c[:3],.50),ec=np.array(c[:3])*.57,lw=.8,zorder=6)
    bounds=(26.,-46.,190.,55.)
    lat_c=20.
    t,h=.022,.386
    w=(bounds[2]-bounds[0])/(bounds[3]-bounds[1])*np.cos(np.deg2rad(lat_c))*h*f.get_figheight()/f.get_figwidth()
    x=.459-w/2
    main=axis(f,x,t,w,h,None)
    main.set_gid('regional-map')
    centres=draw(main,bounds,lat_c)
    islands=['PLW','FSM','MHL','KIR','NRU','SLB','VUT','TUV','WSM','FJI','TON']
    for k in ['CYP','PSE','KWT','BHR','MDV','SGP','BRN',*islands]:
        dot(main,centres[k],k,9)
    labels=[('CHN','China',103,35),('IND','India',78.6,22.5),('KAZ','Kazakhstan',67.2,48.6),
            ('SAU','Saudi\nArabia',44.7,23.3),('IRN','Iran',54,32.6),('IDN','Indonesia',119,-4.8),
            ('AUS','Australia',134,-25),('MNG','Mongolia',104.6,46.6),('JPN','Japan',139,37.2)]
    for k,name,X,Y in labels:
        main.text(X,Y,name,ha='center',va='center',color=ink(colours[k]),zorder=7,
                  fontsize=8.8 if k in ('AUS','CHN','IND') else 7.6,
                  rotation=42 if k=='JPN' else 0,linespacing=.85)
    cb=f.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),
        cax=axis(f,x+w+.033,t+.013,.015,h-.070,None),orientation='vertical')
    cb.outline.set_linewidth(.65)
    cb.outline.set_edgecolor('#1A1A1A')
    cb.locator=MaxNLocator(7,steps=[1,2,2.5,5,10])
    cb.update_ticks()
    cb.ax.minorticks_on()
    cb.ax.tick_params(labelsize=9.2,pad=4,length=3.2,width=.65)
    cb.ax.tick_params(which='minor',length=1.7,width=.45)
    cb.set_label('Excess risk signal (RR − 1)',fontsize=10.5,labelpad=7)
    rect(f,x+w+.033,t+h-.027,.015,.018,'#EAECEE','#CFD8DC',.55)
    label(f,x+w+.054,t+h-.018,'Outside panel',8.6,False,'#111820')
    # Each label is keyed to a true point inside its economy. The text
    # endpoints alone are placed manually, in local geographic coordinates.
    zooms=[
        ('Persian Gulf',51.5,21.,31.6,[
            ('KWT','Kuwait',48.35,28.7),('BHR','Bahrain',51.35,26.6),
            ('QAT','Qatar',52.9,25.85),('ARE','UAE',57.4,24.5)]),
        ('South & Central Asia',78.,-2.5,45.,[
            ('AFG','Afghanistan',64.9,18.1),('TJK','Tajikistan',79.9,41.2),
            ('BGD','Bangladesh',89.3,13.8),('MDV','Maldives',66.,5.)]),
        ('Southeast Asia',111.5,-9.,17.,[
            ('SGP','Singapore',106.0,4.15),('BRN','Brunei',114.,8.5)]),
        ('Pacific Islands',166.,-27.,20.,[
            ('PLW','Palau',138.,11.6),('FSM','Micronesia',156.0,15.7),
            ('MHL','Marshall Is.',175.2,12.2),('KIR','Kiribati',196.8,4.9),
            ('NRU','Nauru',160.9,1.3),('SLB','Solomon Is.',156.3,-1.6),
            ('TUV','Tuvalu',185.,-5.7),('VUT','Vanuatu',160.8,-18.8),
            ('FJI','Fiji',173.3,-22.1),('WSM','Samoa',192.,-11.6),
            ('TON','Tonga',190.,-22.6)])]
    assert len({k for *_,places in zooms for k,*_ in places})==21
    for j,(title,mid,lo,hi,places) in enumerate(zooms,1):
        x,t,w,h=.018+.244*(j-1),.460,.232,.181
        a=axis(f,x,t,w,h,None)
        a.set_gid('inset-'+str(j))
        lat_c=.5*(lo+hi)
        width=.5*(hi-lo)/np.cos(np.deg2rad(lat_c))*w*f.get_figwidth()/(h*f.get_figheight())
        centres=draw(a,(mid-width,lo,mid+width,hi),lat_c,True)
        label(f,x,t-.014,title,10,True,'#000000')
        for k,name,X,Y in places:
            z=centres[k]
            right=X>z[0]
            colour='#243649'
            if k=='TJK':colour=ink(colours['CHN'])
            a.plot([z[0],X],[z[1],Y],lw=.45,color=colour,zorder=5)
            # Use light ink on dark polygons, retaining the same thin leader.
            if k in ('KWT','AFG','BGD','ARE','QAT','BHR'):
                from shapely.geometry import LineString
                leader=LineString([z,(X,Y)])
                for code,shape in zip(study.code,study.geometry):
                    if ink(colours[code])!='#FFFFFF' or not shape.intersects(leader):continue
                    segment=leader.intersection(shape)
                    for bit in getattr(segment,'geoms',[segment]):
                        if bit.geom_type=='LineString' and bit.length>0:
                            a.plot(*bit.xy,lw=.45,color='white',zorder=5.1)
            dot(a,z,k,15)
            vertical=k in ['BGD','AFG']
            a.text(X if vertical else X+(.018 if right else -.018)*width,Y-.035*(hi-lo) if vertical else Y,
                   name,ha='center' if vertical else ('left' if right else 'right'),
                   va='center',fontsize=7.7,color=colour,zorder=7)
    f.canvas.draw()
    for a in [main,*[a for a in f.axes if str(a.get_gid()).startswith('inset-')]]:
        extents=[txt.get_window_extent(f.canvas.get_renderer()) for txt in a.texts]
        for i,bb in enumerate(extents):
            assert bb.x0>a.bbox.x0 and bb.x1<a.bbox.x1 and bb.y0>a.bbox.y0 and bb.y1<a.bbox.y1,a.texts[i].get_text()
            assert all(not bb.overlaps(prev) for prev in extents[:i]),a.texts[i].get_text()

def spatial(conservative=False):
    panel=read(S2/'panel.csv')
    sub=read(S2/'subregions.csv')
    p85=read(S1/'main_summary.csv').set_index('pollutant').loc['PM2.5','p85']
    assert (panel.pm25.gt(p85)==panel.above_p85).all()
    key='ers_bprf' if conservative else 'ers_mean'
    f=canvas(h=10.4,w=13.6)
    map_panels(f,panel[panel.year.eq(2019)],key)
    for x,t,k in [(.187,.024,'A'),(.018,.670,'B'),(.343,.670,'C'),(.665,.670,'D')]:
        label(f,x,t,k,13,True,'#000000')
    a,b,c=[axis(f,x,.686,w,.215) for x,w in [(.070,.231),(.396,.229),(.713,.261)]]
    a.set_gid('paired-slope')
    c.set_gid('economies-p85')
    for ax in (a,b,c):
        ax.yaxis.set_minor_locator(mpl.ticker.AutoMinorLocator())
        ax.tick_params(labelsize=10,length=3.2,width=.65,pad=3,colors='#1A1A1A')
        ax.tick_params(which='minor',length=1.7,width=.45,colors='#1A1A1A')
        ax.grid(axis='y',color='#EAEEF2',lw=.42,ls=':')
        for sp in ('bottom','left'):
            ax.spines[sp].set_linewidth(.65)
            ax.spines[sp].set_color('#1A1A1A')
    from scipy.stats import gaussian_kde
    ends=panel[panel.year.isin([2010,2019])][key]
    yrange=ends.max()-ends.min()
    a.set_ylim(ends.min()-.065*yrange,ends.max()+.075*yrange)
    paired=panel.pivot(index='iso3',columns='year',values=key)[[2010,2019]]
    assert len(paired)==62 and np.isfinite(paired).all().all()
    regions=panel[panel.year.eq(2019)].set_index('iso3').loc[paired.index,'subregion']
    for (_,v),region in zip(paired.iterrows(),regions):
        a.plot([0,1],v.values,color=REG[region],alpha=.32,lw=.55,zorder=2)
    means=[]
    for j,yr in enumerate([2010,2019]):
        d=panel[panel.year.eq(yr)].set_index('iso3').loc[paired.index]
        assert regions.equals(d.subregion)
        means.append(np.average(d[key],weights=d.population))
        vals=d[key].to_numpy()
        side=2*j-1
        y=np.linspace(min(vals),max(vals),200)
        density=gaussian_kde(vals)(y)
        spine=j+side*.064
        a.fill_betweenx(y,spine,spine+side*.38*density/density.max(),fc='#D6E2EE',
                        ec='#7195B9',alpha=.55,lw=.65,zorder=2)
        a.boxplot(vals,positions=[spine],widths=.056,patch_artist=True,showfliers=False,
            boxprops=dict(facecolor='white',edgecolor='#1A1A1A',linewidth=.65),zorder=3,
            medianprops=dict(color='#111111',lw=1),
            capprops=dict(color='#222222',lw=.6),whiskerprops=dict(color='#222222',lw=.6))
        rgba=mpl.colors.to_rgba_array(regions.map(REG).to_list(),alpha=.50)
        a.scatter(np.full(62,j),vals,fc=rgba,ec=.65*rgba[:,:3],s=9,lw=.8,zorder=4)
    a.plot([0,1],means,color='black',lw=2.0,marker='D',ms=7.2,mfc='black',mec='white',mew=.65,zorder=5)
    a.set_xlim(-.49,1.49)
    a.set_xticks([0,1],['2010','2019'])
    a.set_ylabel('Excess risk signal (RR − 1)',fontsize=11,labelpad=4)
    b.set_ylabel('Subregional PWERS (RR − 1)',fontsize=11,labelpad=5)
    years=np.arange(2010,2020)
    bot=np.zeros(len(years))
    for reg,col in REG.items():
        d=sub[sub.subregion==reg].sort_values('year')
        assert np.array_equal(years,d.year)
        b.plot(years,d[key],color=col,lw=1.55,marker='o',ms=4.4,mew=.8,
               mec=np.array(mpl.colors.to_rgb(col))*.65,mfc=mpl.colors.to_rgba(col,.50))
        c.bar(years,d.n_above,color=col,width=.56,bottom=bot,ec='white',lw=.45)
        bot+=d.n_above.to_numpy()
    b.margins(y=.085)
    b.set_xticks(years[::2])
    b.xaxis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))
    b.set_xlim(2009.68,2019.32)
    b.set_xlabel('Year',fontsize=10.5,labelpad=3)
    c.set_ylabel('Economies above p85 (n)',fontsize=11,labelpad=4)
    c.set_yticks(np.arange(0,26,5))
    c.set_ylim(0,25)
    assert np.array_equal(bot,panel.groupby('year').above_p85.sum().to_numpy()) and max(bot)<=25
    c.set_xticks(years,years.astype(str),rotation=35,ha='right',rotation_mode='anchor')
    c.tick_params(axis='x',labelsize=9.5)
    c.set_xlim(2009.38,2019.62)
    legend(f,.974,[(patch(v),k) for k,v in REG.items()]+[
        (Line2D([],[],ls='None',color='black',marker='D',ms=6.8),'Population-weighted mean')],
        sz=10.8,columnspacing=1.7,handlelength=1.65,frameon=False)
    curve='conservative relative risk (RR) from the Burden of Proof risk function (BPRF)' if conservative else 'mean relative risk (RR)'
    counts=', '.join(str(int(n)) for n in bot)
    cap=(f"PM₂.₅ excess risk signals (ERS) equal the {curve} minus one. "
         "(A) ERS in 62 Asia-Pacific economies in 2019. Dots locate selected economies. "
         "Natural Earth boundaries use a standard parallel of 20°N on the main map and the central latitude in each inset. "
         "(B) Lines pair economies across years. Half-violins show densities. Boxes span quartiles with median bars and whiskers to the furthest observations within 1.5 interquartile ranges. "
         f"Diamonds indicate population-weighted means ({means[0]:.3f} and {means[1]:.3f}). "
         "(C) Subregional population-weighted mean ERS (PWERS). "
         f"(D) Annual counts above the 85th percentile of Stage 1 exposure (p85, {p85:.3f} µg/m³) from 2010 to 2019 were {counts}.")
    return f,cap




def item(df,m,scenario='observed',track='Mean RR',rank='rerank'):
    s=df[df.metric.eq(m)&df.track.eq(track)&df.scenario.eq(scenario)&df['rank'].eq(rank)].copy()
    assert not s.empty, (m,scenario,track,rank)
    return s.sort_values('year')

def levels(annual,m,track):
    data=annual[annual.year.eq(2019)&annual.track.eq(track)&annual.metric.eq(m)&annual['rank'].eq('rerank')]
    return data.set_index('scenario').loc[POL]

_REGIONAL_METRIC = dict(zip(METRICS,('PWERS (RR − 1)','Absolute inequality, D','Relative inequality, R',
                                      'SII','RII',MET[CI])))

def _wide_axes(a):
    a.grid(False)
    a.grid(axis='y',color='#EAEEF2',ls=':',lw=.42)
    a.minorticks_on()
    a.tick_params(labelsize=9.7,length=3.2,width=.65,pad=3.2,colors='#1A1A1A')
    a.tick_params(which='minor',length=1.7,width=.45,colors='#1A1A1A')
    for spine in a.spines.values():
        spine.set_linewidth(.65)
        spine.set_color('#1A1A1A')
    a.xaxis.label.set_size(10.8)
    a.yaxis.label.set_size(10.8)

def _wide_letter(f,x,t,key):
    label(f,x-.053,t,key,13,True,'#000000')

def _lens(color):
    rgb=np.asarray(mpl.colors.to_rgb(color))
    return (*rgb,.50),tuple(.74*rgb)

def _lens_key(color,size=7,marker='o'):
    face,edge=_lens(color)
    return Line2D([],[],ls='none',marker=marker,ms=size,mec=edge,mew=.8,mfc=face)

def _mean_fit_band(a,x,weight,rank,mid,y,mean,slope):
    """HC1 pointwise limits about the archived line, with economies as independent units."""
    w=weight/weight.sum()
    X=np.column_stack((np.ones_like(rank),rank-mid))
    residual=y-(mean+slope*(rank-mid))
    np.testing.assert_allclose(X.T@(w*residual),0,atol=1e-10)
    h=np.linalg.inv(X.T@(w[:,None]*X))
    score=(w*residual)[:,None]*X
    n,k=X.shape
    cov=n/(n-k)*h@score.T@score@h.T
    design=np.column_stack((np.ones_like(x),x-mid))
    radius=1.96*np.sqrt(np.sum((design@cov)*design,axis=1))
    fit=mean+slope*(x-mid)
    a.fill_between(x,fit-radius,fit+radius,fc='#E2E8F0',ec='none',zorder=.7)

def fig4():
    annual=read(S2/'annual.csv')
    data=read(S2/'panel.csv').query('year==2019').sort_values('population',ascending=False)
    assert len(data)==data.iso3.nunique()==62 and set(data.subregion)==set(REG)
    f=canvas(8.8,14.2)
    blue,brick='#1F4E78','#B63E36'
    inner,outer=('#7FA6C9',.36),('#CBDCEB',.38)
    xx=[.064,.409,.731]
    w=.249
    for j,l in enumerate('ABCDEF'):
        _wide_letter(f,xx[j%3],.026+.414*(j//3),l)
    def draw(a,m):
        main=item(annual,m)
        alt=item(annual,m,track='BPRF')
        for tr in [main,alt]:
            assert np.array_equal(tr.year,np.arange(2010,2020)) and np.isfinite(tr.estimate).all()
        _wide_axes(a)
        a.fill_between(main.year,main.total_low,main.total_high,color=outer,ec='none',zorder=.5)
        a.fill_between(main.year,main.conditional_low,main.conditional_high,color=inner,ec='none',zorder=.7)
        a.plot(main.year,main.estimate,lw=1.75,color=blue,marker='o',ms=3.8,mew=.35,mec=blue,zorder=3)
        a.plot(alt.year,alt.estimate,lw=1.45,color=brick,ls='--',marker='o',ms=3.6,
               mfc='white',mec=brick,mew=1,zorder=4)
        a.margins(y=.083)
        yearax(a)
        a.set_xlabel('Year',labelpad=4)
        if m in ('SII',CI):
            unit=.5 if m=='SII' else .04
            a.set_yticks(np.arange(-1,4)*unit)
            a.set_ylim(-1.11*unit,3.26*unit)
            assert main.total_low.min()>a.get_ylim()[0] and main.total_high.max()<a.get_ylim()[1]
            a.set_xticks([2010,2015,2019])
            a.tick_params(axis='x',labelsize=9)
            a.axhline(0,color='#4D555A',ls=(0,(4,3)),lw=.82,zorder=2)
        if m==CI:
            a.spines['left'].set_visible(False)
            a.spines['right'].set_visible(True)
            a.yaxis.tick_right()
            a.yaxis.set_label_position('right')
            a.yaxis.set_major_formatter(FuncFormatter(lambda value,_:f'{value:.2f}'.replace('-','−')))
    for i,m in enumerate(['PWERS','D','R']):
        a=axis(f,xx[i],.052,w,.298)
        draw(a,m)
        a.set_ylabel(_REGIONAL_METRIC[m],labelpad=6)
    for i,m in enumerate(['SII',CI]):
        a=axis(f,xx[0]+.136*i,.466,.113,.298)
        draw(a,m)
        a.set_ylabel(MET[m],labelpad=5)
    a=axis(f,xx[1],.466,w,.298)
    _wide_axes(a)
    weight=data.population.to_numpy()
    rank=data.ridit_full.to_numpy()
    mid=np.average(rank,weights=weight)
    np.testing.assert_allclose(mid,.5,atol=1e-12)
    scale=1.08e6
    a.set_gid('gdp-bubbles')
    face,edge=zip(*map(_lens,data.subregion.map(REG)))
    area=weight/scale
    a.scatter(rank,data.ers_mean,s=area,fc=face,ec=edge,lw=.85,zorder=2)
    # A small centre point keeps the lowest-population economies locatable.
    tiny=area<4
    a.scatter(rank[tiny],data.ers_mean[tiny],s=2.4,fc=np.asarray(face)[tiny],
              ec=np.asarray(edge)[tiny],lw=.8,zorder=3)
    x=np.linspace(0,1,201)
    for key,tr,color,ls in [('ers_mean','Mean RR','#1A1A1A','-'),('ers_bprf','BPRF',brick,'--')]:
        mean=levels(annual,'PWERS',tr).loc['observed','estimate']
        slope=-levels(annual,'SII',tr).loc['observed','estimate']
        np.testing.assert_allclose(mean,np.average(data[key],weights=weight),atol=1e-11)
        if key=='ers_mean':
            _mean_fit_band(a,x,weight,rank,mid,data[key].to_numpy(),mean,slope)
        a.plot(x,mean+slope*(x-mid),color=color,ls=ls,lw=1.7 if key=='ers_mean' else 1.45,zorder=4)
    a.set_xlim(-.037,1.037)
    a.set_ylim(0,2.27)
    a.set_yticks(np.arange(0,2.1,.5))
    a.set_ylabel('Excess risk signal (RR − 1)',labelpad=5)
    a.set_xlabel('Population-weighted GDP rank',labelpad=4)
    anchors={'AFG':('Afghanistan',.075,2.155,'left'),'IND':('India',.355,2.055,'left'),
             'CHN':('China',.685,1.94,'right'),'KWT':('Kuwait',.861,2.12,'right'),
             'IDN':('Indonesia',.411,1.01,'right'),'AUS':('Australia',.855,.907,'right')}
    for iso,(name,tx,ty,align) in anchors.items():
        row=data[data.iso3==iso].iloc[0]
        radius=np.sqrt(row.population/scale)/2
        a.annotate(name,xy=(row.ridit_full,row.ers_mean),xytext=(tx,ty),ha=align,va='center',
                   fontsize=8,color='#1A1A1A',arrowprops=dict(arrowstyle='-',lw=.56,color='#444F5A',
                   shrinkA=1.3,shrinkB=radius+.75),zorder=5)
    assert len(a.texts)==6
    a=axis(f,xx[2],.466,w,.298)
    a.set_gid('policy-profile')
    _wide_axes(a)
    a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    z=np.arange(5)
    profiles=[('PWERS','Mean RR',blue,'-','o'),('PWERS','BPRF',brick,'--','o'),
              ('D','Mean RR','#2A7B6F','-.','s'),('SII','Mean RR','#9E6B25','-.','D')]
    series=[]
    spans=[]
    for j,(m,tr,c,style,mark) in enumerate(profiles):
        rows=levels(annual,m,tr)
        pct=rows.reduction_pct_estimate.to_numpy()[1:]
        assert np.isfinite(pct).all()
        np.testing.assert_allclose(pct,100*(1-rows.estimate.to_numpy()[1:]/rows.estimate.iloc[0]),atol=2e-10)
        # Open the gap at IT-4 so that the BPRF upper cap clears the next segment.
        offset=(-1 if j%2==0 else 1)*np.array([.062,.062,.062,.088,.062])
        if m=='PWERS':
            spans.append(f'{pct[0]:.1f}–{pct[-1]:.1f}%')
            lo=rows.reduction_pct_total_low.to_numpy()[1:]
            hi=rows.reduction_pct_total_high.to_numpy()[1:]
            assert ((0<=lo)&(lo<=pct)&(pct<=hi)&(hi<=105)).all()
            a.errorbar(z+offset,pct,yerr=[pct-lo,hi-pct],fmt='none',ecolor=c,
                       capsize=2.5,capthick=.95,elinewidth=.95,zorder=2)
        curve,=a.plot(z+offset,pct,color=c,lw=1.6,ls=style,marker=mark,ms=4.35,
                      mfc='white' if j==1 else c,mec=c,mew=.95 if j==1 else .55,zorder=3)
        series.append(curve)
    a.set_xlim(-.30,4.30)
    a.set_ylim(0,105)
    a.set_yticks(np.arange(0,101,20))
    a.set_ylabel('Reduction from 2019 level (%)',labelpad=5)
    a.set_xticks(z,['IT-1\n(35)','IT-2\n(25)','IT-3\n(15)','IT-4\n(10)','AQG\n(5)'])
    a.set_xlabel('WHO '+PM+' target (µg/m³)',labelpad=4)
    legend(f,.890,[(series[0],'Mean RR'),(series[1],'BPRF'),
                   (patch(inner),'Conditional 95% CI'),(patch(outer),'Propagated 95% UI')],
           sz=10.1,x=.335,handlelength=2.1,columnspacing=1.8,handletextpad=.55)
    legend(f,.890,list(zip(series,['PWERS (Mean RR)','PWERS (BPRF)','D','SII'])),
           sz=9.8,x=.826,handlelength=2.05,columnspacing=1.35,handletextpad=.5)
    legend(f,.951,[(_lens_key(c),s) for s,c in REG.items()],sz=10.2,x=.335,
           columnspacing=1.54,handlelength=1.05,handletextpad=.45)
    label(f,.686,.951,'Population',10.2)
    for j,num in enumerate([10,100,1000]):
        x=[.752,.812,.888][j]
        marker=_lens_key('#879BAD',np.sqrt(num*1e6/scale))
        marker.set_data([x],[.049])
        marker.set_transform(f.transFigure)
        f.add_artist(marker)
        label(f,x+[.007,.011,.021][j],.951,f'{num}M',10.2)
    assert not a.texts and not a.patches and len(a.containers)==2
    cap=('Regional PM₂.₅ signals and inequality. (A) Population-weighted mean excess risk signal (PWERS). '
         '(B, C) Difference (D) and ratio (R) between population-weighted 90th and 10th percentiles. '
         '(D) Slope index of inequality (SII) and concentration index by disadvantage. '
         'Solid and dashed curves show mean relative risk (RR) and the Burden of Proof risk function (BPRF), respectively. '
         'Blue bands show conditional 95% confidence intervals and propagated 95% uncertainty intervals for mean RR. '
         '(E) Bubble area scales with population. Dots locate small economies. Slopes equal −SII across 2019 GDP ranks from poorest to richest. '
         'Grey shading shows the mean fit’s pointwise 95% confidence band (HC1 robust errors assuming independent economies). '
         '(F) Reductions under WHO targets relative to 2019. Error bars show propagated 95% uncertainty intervals for PWERS. '
         f'PWERS reductions span {spans[0]} (mean RR) and {spans[1]} (BPRF). D and SII use mean RR. Offsets separate trajectories.')
    return f,cap

def _regional_panels():
    f=canvas(8.6,13.75)
    for j,m in enumerate(METRICS):
        x=[.065,.396,.727][j%3]
        t=.105+.438*(j//3)
        _wide_letter(f,x,t-.026,'ABCDEF'[j])
        a=axis(f,x,t,.251,.326)
        _wide_axes(a)
        _wide_axes(a)
        a.set_ylabel(_REGIONAL_METRIC[m],labelpad=6)
        yield f,j,m,a

def _scenario_path(a,d,c,style,marker,lw=1.65,ms=4.7,hollow=False):
    assert np.isfinite(d.estimate).all()
    a.plot(d.year,d.estimate,color=c,lw=lw,ls=style,marker=marker,ms=ms,
           mec=c if hollow else 'white',mfc='white' if hollow else c,mew=.78 if hollow else .42)

_REGIONAL_CAPTION = ('(A) Population-weighted mean excess risk signal (PWERS). (B, C) Difference (D) and ratio (R) '
                     'between population-weighted 90th and 10th percentiles. (D, E) Slope and relative indices of inequality '
                     '(SII and RII). (F) Concentration index by disadvantage. ')

def figS7():
    annual=read(S2/'annual.csv')
    mode=['observed','cap_p85','restrict_p85','loglinear_p85']
    colors=['#1F4E78','#2A7B6F','#CF8346','#6C558F']
    styles=['-','--','-.',':']
    titles=['Observed','Cap at p85','Restrict to p85 or below','Log-linear tail']
    for f,j,m,a in _regional_panels():
        for u,sc in enumerate(mode):
            v=item(annual,m,sc)
            _scenario_path(a,v,colors[u],styles[u],'os^D'[u],[2.15,1.65,1.65,1.2][u],[6.3,4.5,5.35,3.75][u],u==3)
        yearax(a)
        zero(a,1 if m in ['R','RII'] else 0)
        a.margins(y=.1)
        a.set_xlabel('Year',labelpad=4)
    legend(f,.036,[(line(c,s,m),title) for c,s,m,title in zip(colors,styles,'os^D',titles)],sz=10.35)
    v=item(annual,'PWERS','restrict_p85')
    n=int(item(annual,'PWERS').n_countries.iloc[-1])
    p85=read(S1/'main_summary.csv').set_index('pollutant').loc['PM2.5','p85']
    return f,('Sensitivity of the mean relative risk (RR) series to PM₂.₅ concentrations above the upper scoring limit '
              f'(p85, {p85:.3f} µg/m³). '+_REGIONAL_CAPTION+
              f'Capping retains all {n} economies. Restriction excludes country-years above p85 and recalculates ranks, '
              f'retaining {int(v.n_countries.min())}–{int(v.n_countries.max())} economies per year. '
              'The log-linear extension continues the local slope at p85 and overlaps the observed series.')

def figS8():
    annual=read(S2/'annual.csv')
    exc=read(S2/'exclusions.csv')
    for f,j,m,a in _regional_panels():
        full=item(annual,m)
        a.set_xticks([.5,3.5],['2010','2019'])
        a.set_xlim(-.75,4.75)
        a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        a.axvline(2,lw=.65,color=GRID)
        for yr,loc in [(2010,0),(2019,3)]:
            base=full[full.year==yr].estimate.iloc[0]
            a.hlines(base,loc-.66,loc+1.66,color='#444444',ls='--',lw=1.1,zorder=2)
            for u,rank in enumerate(('rerank','fixed')):
                d=item(exc,m,rank=rank)
                sub=d[d.year==yr].sort_values('excluded')
                assert len(sub)==62 and sub.excluded.nunique()==62
                val=sub.estimate.to_numpy()
                shift=np.random.default_rng(2607).uniform(-.33,.33,62)
                pick=sub.excluded.eq('CHN')
                fill,edge=_lens([BLUE,TEAL][u])
                a.scatter(loc+u+shift[~pick],val[~pick],s=17,fc=fill,ec=edge,lw=.8,zorder=3)
                fill,edge=_lens(RED)
                a.scatter(loc+u,val[pick],s=45,fc=fill,marker='D',ec=edge,lw=.8,zorder=4)
        a.margins(y=.09)
        a.set_xlabel('Year',labelpad=4)
    legend(f,.036,[(_lens_key(BLUE),'Updated ranks'),(_lens_key(TEAL),'Fixed ranks'),(_lens_key(RED,6,'D'),'China omitted'),(line('#444444','--'),'Full panel')],sz=10.3)
    return f,('Leave-one-country-out analysis using the mean relative risk curve. '+_REGIONAL_CAPTION+
              'Each point represents one exclusion. Diamonds mark exclusion of China. Fixed ranks retain GDP ridits from the full panel. Only gradient measures depend on ranks.')

def figS9():
    annual,rolling,gdp=[read(S2/(fname+'.csv')) for fname in ('annual','rolling_annual','no_GDP_annual')]
    for f,j,m,a in _regional_panels():
        _scenario_path(a,item(annual,m),BLUE,'-','o',2.05,6.4)
        _scenario_path(a,item(rolling,m),ORANGE,'--','s',1.65,4.6)
        _scenario_path(a,item(gdp,m),TEAL,':','^',1.2,4,True)
        yearax(a)
        zero(a,1 if m in ['R','RII'] else 0)
        a.margins(y=.1)
        a.set_xlabel('Year',labelpad=4)
    legend(f,.036,[(line(BLUE,'-','o'),'Annual exposure'),(line(ORANGE,'--','s'),'Trailing 3-year mean'),(line(TEAL,':','^'),'Excluding imputed GDP')],sz=10.35)
    return f,('Annual and smoothed exposure inputs and sensitivity to imputed GDP. '+_REGIONAL_CAPTION+
              'All panels use the mean relative risk curve. The first complete 3-year window spans 2010–2012. A separate annual analysis removes country-years with imputed GDP.')

def figS10():
    annual=read(S2/'annual.csv')
    cols=[BLUE,RED]
    tracks=['Mean RR','BPRF']
    for f,j,_,a in _regional_panels():
        m=['PWERS','D','SII'][j%3]
        if j<3:
            a.set_ylabel('95% interval width: '+m,labelpad=6)
            for i,tr in enumerate(tracks):
                data=item(annual,m,track=tr)
                for k,col in enumerate(['propagated_width','conditional_width']):
                    a.plot(data.year,data[col],color=cols[i],lw=1.65,ls=['-','--'][k],marker=['o','^'][i],ms=4.7,mec='white',mew=.44)
            yearax(a)
            a.set_ylim(bottom=-.04*a.get_ylim()[1])
            a.set_xlabel('Year',labelpad=4)
        else:
            a.set_ylabel('2019 '+m,labelpad=6)
            xp=np.arange(6)
            for i,tr in enumerate(tracks):
                data=levels(annual,m,tr)
                xpos=xp+(i-.5)*.24
                a.vlines(xpos,data.total_low,data.total_high,lw=1.5,color=cols[i])
                a.plot(xpos,data.estimate,marker=['o','^'][i],ls='None',ms=5.7,color=cols[i],mec='white',mew=.45)
            a.set_xticks(xp,POL_LABEL)
            a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
            a.set_xlim(-.42,5.42)
            a.set_xlabel('WHO '+PM+' target (µg/m³)',labelpad=5)
            zero(a)
    legend(f,.036,[(line(BLUE,'None','o'),'Mean RR'),(line(RED,'None','^'),'BPRF'),(line(GREY),'Propagated 95% UI'),(line(GREY,'--'),'Conditional 95% CI')],sz=10.35)
    return f,('Uncertainty and policy scenarios for the PM₂.₅ mean relative risk (RR) curve and Burden of Proof risk function (BPRF). (A–C) Widths of propagated 95% uncertainty intervals (UI) and conditional 95% confidence intervals (CI) for the population-weighted mean excess risk signal (PWERS), interpercentile difference (D) and slope index of inequality (SII). '
              '(D–F) Estimates with propagated 95% UI under observed exposures and WHO interim targets (IT) and guideline (AQG). Offsets separate the curves.')





def main():
    cmds = {
        '1': fig1, '2': fig2, '3': spatial, '4': fig4,
        'S1': lambda: strata(1), 'S2': lambda: strata(2), 'S3': lambda: strata(3),
        'S4': figS4, 'S5': figS5, 'S6': lambda: spatial(True),
        'S7': figS7, 'S8': figS8, 'S9': figS9, 'S10': figS10,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figures', nargs='*', help='Optional figure keys (e.g., 1 2 3 4 S1 ... S10)')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for key in (args.figures or cmds):
        name = ('Fig ' if key.startswith('S') else 'FIG ') + key
        fig, _ = cmds[key]()
        save_figure(fig, name)
        del fig
        gc.collect()


if __name__ == '__main__':
    main()

import os, argparse, sys, shutil
from matplotlib.axes import Axes
from matplotlib.patches import Patch
from scipy.stats import fisher_exact, chi2_contingency
import seaborn as sns
from seaborn.matrix import ClusterGrid
from matplotlib import pyplot as plt
from pathlib import Path
from typing import Literal
import pandas as pd
from dataclasses import dataclass

"""
AMR finder analysis script. Remeber to use optionals like --class, --element, --subclass, otherwise no output is made 

--input     <amrfinder output>. A path to a single tsv file or path to a folder
--host-file <host data> (.tsv). a tsv with ids and groups
--output    output directory (default: output)

optional: 
    --class     # use 'Class' header
    --element   # use 'Element_symbol' header
    --subclass  # use 'Subclass' header
    --test      # delete output if set 
"""


def parse_amr_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="amrfinder", required=True)

    amrfinder = subparsers.add_parser("amrfinder")
    amrfinder.add_argument("-i","--input", help="folder with amrfinder output or singular file (.tsv) ", required=True)
    amrfinder.add_argument("-f", "--host-file", help="a grouping file containing the id and a grouping (.tsv) e.g. [Sample_id, Host]", required=True)
    amrfinder.add_argument("-o","--output", required=True, help="output directory") 
    amrfinder.add_argument("--class", dest="by_class", help="use 'Class' header", action="store_true")
    amrfinder.add_argument("--element", dest="by_element", help="use 'Element_symbol' header", action="store_true")
    amrfinder.add_argument("--subclass", dest="by_subclass", help="use 'Subclass' header", action="store_true")
    amrfinder.add_argument("--test", help="run in test mode; will delete output", action="store_true")
    return parser.parse_args(argv) # parse_args reads argv[1:] automatically if None

# for versatility
def read_amrfinder_data(path_amr: str, 
                        suffix: str = ".tsv") -> dict[str, pd.DataFrame]:
    input_path = Path(path_amr)
    if input_path.is_file():
        files = [input_path]
    elif input_path.is_dir():
        files = [f for f in input_path.glob(f"*{suffix}")]
    else:
        raise FileNotFoundError(f"no files found with {suffix} at {path_amr}")
    print(f"Read {len(files)} amr files")
    sample_storage: dict[str, pd.DataFrame] = {}
    for f in files:
        sample_storage[f.stem] = pd.read_csv(f, sep="\t")
    return sample_storage

def read_group_data(path_group: str) -> pd.DataFrame:
    input_path = Path(path_group)
    if not input_path.exists() or not input_path.is_file():
        raise FileNotFoundError(f"{path_group} not found")

    if input_path.suffix.lower() == ".tsv":
        host_data = pd.read_csv(path_group, sep="\t")
    elif input_path.suffix.lower() == ".csv":
        host_data = pd.read_csv(path_group, sep=",")
    else:
        raise ValueError(f"unsupported file type: {input_path.suffix}")
    host_data.sort_values(host_data.columns[1], inplace=True)
    
    if host_data.iloc[:,1].isnull().any():
        raise ValueError(f"missing grouping values")
    if host_data.iloc[:,0].isnull().any():
        raise ValueError("missing ids")
    if host_data.shape[1] != 2:
        raise ValueError("grouping file must have 2 columns [id, grouping] -- grouping usually host")
    if len(host_data.iloc[:,0].unique()) != len(host_data.iloc[:,0]):
        raise ValueError("duplicate host ids found")
    return host_data

def create_proportion_table(sample_storage: dict[str, pd.DataFrame], 
                            host_data: pd.DataFrame,
                            header: str) -> pd.DataFrame:
    if not header:
        raise ValueError("header must be specified")
    # unique rows from sample_storage for y-axis
    rows: set[str] = set()
    for f in sample_storage.values():
        rows.update(f[header])
    print(f"amr_{header.lower()}_count: {len(rows)}")

    # unique columns from host_data for x-axis
    columns: set[str] = set(host_data.iloc[:,1])
    print(f"group_count: {len(columns)}")

    prev_table: pd.DataFrame = pd.DataFrame(data=0, #init with zeros
                                            index=sorted(rows), 
                                            columns=sorted(columns))
    for i in range(len(host_data)):
        id, group = host_data.iloc[i,0], host_data.iloc[i,1]
        if id in sample_storage.keys():
            for Class in sample_storage[id][header].unique():
                prev_table.loc[Class, group] += 1

    #series has labels too
    group_sizes: pd.Series = host_data.iloc[:, 1].value_counts()
    prop_table: pd.DataFrame = prev_table.div(group_sizes, axis=1).round(4)

    prop_table.index.name = header
    return prop_table

def create_pres_abs_table(sample_storage: dict[str, pd.DataFrame], 
                          host_data: pd.DataFrame,
                          header: str) -> pd.DataFrame:
    if not header:
        raise ValueError("header must be specified")
    rows = set(host_data.iloc[:,0])
    columns = set()
    for df in sample_storage.values():
        columns.update(df[header])
    pres_abs_table: pd.DataFrame = pd.DataFrame(data = 0, 
                                                index=sorted(rows), 
                                                columns=sorted(columns))
    host_data = host_data.set_index(host_data.columns[0])
    pres_abs_table = host_data.join(pres_abs_table)
    print(f"looking at rows in amr_output for header {header!r}")

    for id in sample_storage:
        for col in sample_storage[id][header]:
            pres_abs_table.loc[id, col] = 1
    print(f"{header!r} across {len(rows)} ids (duplicates not counted):")
    return pres_abs_table

#TODO: add fisher test calculation
def calculate_fishers_exact_test(pres_abs_table: pd.DataFrame) -> pd.DataFrame:
    assert len(pres_abs_table.iloc[:,1]) > 0, "no groups" 

@dataclass
class HeatmapConfig:
    title: str = "Heatmap"
    width: float = 12
    height: float = 12
    cmap: str = "Reds"
    ylabel: str = "samples"
    annot: bool = True
    yticklabel: bool = True

    # non sns.heatmap params for heatmap
    prop_cutoff: float = 0.025 # min proportion to show

# DEPRECATED: as of 15-12-2026 - use generate_prop_heatmap instead (this plot gave no info)
def generate_pheatmap(resistance_table: pd.DataFrame, config: HeatmapConfig) -> Axes:
    resistance_table_clean = resistance_table.drop(resistance_table.columns[0], axis=1)
    #print(resistance_table_clean.head())
    plot_data: pd.DataFrame = pd.DataFrame(data=resistance_table_clean,  
                                           index=resistance_table_clean.index,
                                           columns=resistance_table_clean.columns)
    figure, axis = plt.subplots(figsize=(config.width, config.height))
    mapped_heat: Axes = sns.heatmap(plot_data, 
                                    ax=axis,
                                    cmap=config.cmap)
    return mapped_heat

# proportion heatmap (presence)
#TODO: add legend with amount of cut columns
def generate_prop_heatmap(proportion_table: pd.DataFrame, config: HeatmapConfig) -> Axes:
    assert not proportion_table.empty, "no data for heatmap"
    assert proportion_table.shape[0] > 1, "heatmap needs more than 1 row"
    assert proportion_table.shape[1] > 1, "heatmap needs more than 1 column"

    plot_data = proportion_table.iloc[:,:]

    # apply prop cutoff
    print(f"applying rowwise prop cutoff: {config.prop_cutoff}")
    plot_data_prop_cut = plot_data[plot_data.sum(axis=1) > config.prop_cutoff]
    assert not plot_data_prop_cut.empty, f"all rows cut in heatmap by prop cutoff: {config.prop_cutoff}"
            
    figure, axis = plt.subplots(figsize=(config.width, config.height))
    #print(plot_data.index.unique())
    print(plot_data_prop_cut.columns.unique())
    heatmap = sns.heatmap(data = plot_data_prop_cut, 
                          ax=axis, 
                          cmap=config.cmap, 
                          annot=config.annot,
                          yticklabels=config.yticklabel)
    return heatmap
    
@dataclass
class Cluster:
    cbar_pos: tuple | None = None
    method: str = "average"
    group_palette: str = "husl"
    cmap: str = "Reds"
    vmin: float = 0
    vmax: float = 1
    row_cluster: bool = False
    col_cluster: bool = True
    figsize: tuple = (12, 12)
    legend_loc: Literal["upper left", "upper right", "best", "lower right"] = "upper left"
    fontsize: int = 6
    yticklabel: bool = False
    max_text_len: int = 20
    legend_anchor: tuple = (1, 1)
    xlabel: str = "Resistance"
    ylabel: str = "samples"

    # NOT part of seaborn Clustermap, used for filtering columns
    cutoff_hits: int = 5


#TODO: add count on y-axis for samples, add count in legend
def generate_clustermap(resistance_table: pd.DataFrame, config: Cluster) -> ClusterGrid:
    if resistance_table.empty or resistance_table.shape[1] < 2:
        raise ValueError("clustermap needs samples, groups, and at least one resistance column")
    if resistance_table.iloc[:, 0].isna().any():
        raise ValueError("clustermap requires a group for every sample")

    groups = resistance_table.iloc[:, 0]
    plot_data = resistance_table.iloc[:, 1:]
    plot_data_hits_cut = plot_data.loc[:, plot_data.sum(axis=0) > config.cutoff_hits]
    print(f"removed {plot_data.shape[1] - plot_data_hits_cut.shape[1]} cols for clustermap")
    
    if plot_data_hits_cut.empty:
        raise ValueError("no resistance columns exceed the clustermap cutoff")
    for header in plot_data_hits_cut.columns:
       new_header = header[:config.max_text_len] + "..." if len(header) > config.max_text_len else header
       plot_data_hits_cut = plot_data_hits_cut.rename(columns={header: new_header})
    
    group_names = groups.unique()
    colors = sns.color_palette(config.group_palette, n_colors=len(group_names))
    group_colors = dict(zip(group_names, colors))
    row_colors = groups.map(group_colors)

    grid = sns.clustermap(
        plot_data_hits_cut,
        cbar_pos=config.cbar_pos,
        method=config.method,
        row_colors=row_colors,
        row_cluster=config.row_cluster,
        col_cluster=config.col_cluster and plot_data_hits_cut.shape[1] > 1, # no clustering if only 1 col
        cmap=config.cmap,
        vmin=config.vmin,
        vmax=config.vmax,
        yticklabels=config.yticklabel
    )
    
    # manipulate the grid structure (mostly x and y labels locations and size)
    grid.ax_heatmap.tick_params(axis="y", labelsize=config.fontsize)
    grid.ax_heatmap.set_xlabel(config.xlabel)
    grid.ax_heatmap.set_ylabel(config.ylabel)

    #legend
    handles = []
    for group in group_names:
        color = group_colors[group]
        legend_item = Patch(facecolor=color, label=str(group))
        handles.append(legend_item)
    grid.ax_heatmap.legend(handles=handles, 
                           title=str(groups.name),
                           loc=config.legend_loc, 
                           bbox_to_anchor=config.legend_anchor)
    return grid

def write_figures_svgs(heat: Axes, 
                       cluster: ClusterGrid,
                       output_dir: Path,
                       name: str) -> None:

    heat.figure.savefig(output_dir / f"{output_dir.name}_{name}_heatmap.svg",
                        bbox_inches="tight")
    
    cluster.savefig(output_dir / f"{output_dir.name}_{name}_clustermap.svg", 
                    bbox_inches="tight")

def main():
    #argparse and output dir
    args = parse_amr_args()
    try:
        output_dir = Path(args.output)
        os.makedirs(output_dir, exist_ok=True)
    except Exception as e:
        raise RuntimeError(f"Failed to create output dir: {e}")

    # read data
    amr_data: dict[str, pd.DataFrame] = read_amrfinder_data(args.input)
    host_data: pd.DataFrame = read_group_data(args.host_file)
    if set(amr_data) > set(host_data.iloc[:,0]):
        print("Sample mismatch detected... trying to match host data")
        host_data_samples = list(host_data.iloc[:,0])
        amr_data = {k:v for k,v in amr_data.items() if k in host_data_samples}
    elif set(amr_data) < set(host_data.iloc[:,0]):
        raise ValueError(f"AMR data missing some host samples: {set(host_data.iloc[:,0]) - set(amr_data)}")
    else:
        print("data read. Starting analysis...")
    

    #TODO: combine output tables into one summary function
    if args.by_class:
        class_proportion_table: pd.DataFrame = create_proportion_table(amr_data, host_data, "Class")
        class_pres_abs_table: pd.DataFrame = create_pres_abs_table(amr_data, host_data, "Class")
        heat_class: Axes = generate_prop_heatmap(class_proportion_table, HeatmapConfig())
        class_cluster: ClusterGrid = generate_clustermap(class_pres_abs_table, Cluster())

        write_figures_svgs(heat = heat_class, 
                            output_dir=output_dir,
                            name="class",
                            cluster=class_cluster)

        # save csvs
        class_proportion_table.to_csv(output_dir / f"{output_dir.name}_class_prop_table.csv")
        class_pres_abs_table.to_csv(output_dir / f"{output_dir.name}_class_pres_abs_table.csv")
    if args.by_element:
        element_proportion_table: pd.DataFrame = create_proportion_table(amr_data, host_data, "Element symbol")
        element_pres_abs_table: pd.DataFrame = create_pres_abs_table(amr_data, host_data, "Element symbol")
        heat_element: Axes = generate_prop_heatmap(element_proportion_table, HeatmapConfig())
        element_cluster: ClusterGrid = generate_clustermap(element_pres_abs_table, Cluster())

        write_figures_svgs(heat = heat_element, 
                            output_dir=output_dir,
                            name="element",
                            cluster=element_cluster)

        # save csvs
        element_proportion_table.to_csv(output_dir / f"{output_dir.name}_element_prop_table.csv")
        element_pres_abs_table.to_csv(output_dir / f"{output_dir.name}_element_pres_abs_table.csv")
    if args.by_subclass:
        subclass_proportion_table: pd.DataFrame = create_proportion_table(amr_data, host_data, "Subclass")
        subclass_pres_abs_table: pd.DataFrame = create_pres_abs_table(amr_data, host_data, "Subclass")
        heat_subclass: Axes = generate_prop_heatmap(subclass_proportion_table, HeatmapConfig())
        subclass_cluster: ClusterGrid = generate_clustermap(subclass_pres_abs_table, Cluster())

        write_figures_svgs(heat = heat_subclass, 
                            output_dir = output_dir,
                            name = "subclass",
                            cluster = subclass_cluster)
        ## csvs
        subclass_proportion_table.to_csv(output_dir / f"{output_dir.name}_subclass_prop_table.csv")
        subclass_pres_abs_table.to_csv(output_dir / f"{output_dir.name}_subclass_pres_abs_table.csv")

    if args.test:
        shutil.rmtree(output_dir)

if __name__ == "__main__":
    main()

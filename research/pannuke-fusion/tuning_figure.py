"""Plot the measured gains on the fixed audit half of the mixed-tile cohort."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tune_thresholds import OUT


def main():
    results=json.loads((OUT/"results.json").read_text())["parts"]["audit"]["estimates"]
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout="constrained",sharey=True)
    policies=("baseline","shared","per_type")
    names=("Original", "Shared confidence", "Per-type confidence")
    colors=("#acb7b4","#208078","#b46133")
    for c,(ax,title) in enumerate(zip(axes,("Inflammatory nuclei","Epithelial nuclei"))):
        for j,(key,label,color) in enumerate(zip(policies,names,colors)):
            values=100*np.array(results[key]["metrics"][c])
            pos=np.arange(2)+(j-1)*.23
            ax.bar(pos,values,.21,label=label,color=color)
            for x,v in zip(pos,values):
                ax.text(x,v+1,f"{v:.1f}",ha="center",fontsize=9)
        ax.set(xticks=[0,1],xticklabels=["Recall","F1"],title=title,ylim=(0,76))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.13)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Percent")
    fig.legend(names,loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle("137 audit tiles · two seeds × three reference banks · mask IoU > 0.50",fontsize=11)
    fig.savefig(OUT/"audit-comparison.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()

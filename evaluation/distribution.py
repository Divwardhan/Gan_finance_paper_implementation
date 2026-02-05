import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

def plot_kde(real, fake, title):
    sns.kdeplot(real, label="Real", linewidth=2)
    sns.kdeplot(fake, label="Synthetic", linewidth=2)
    plt.title(title)
    plt.legend()
    plt.show()

def plot_qq(real, fake, title):
    stats.probplot(real, dist="norm", plot=plt)
    stats.probplot(fake, dist="norm", plot=plt)
    plt.title(title)
    plt.show()


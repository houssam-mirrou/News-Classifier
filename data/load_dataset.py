from datasets import load_dataset



def load_dataset():
    """
    Load the AG News dataset from Hugging Face.
    """

    dataset = load_dataset("SetFit/ag_news")

    return dataset
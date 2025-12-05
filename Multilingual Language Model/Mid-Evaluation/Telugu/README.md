# Corpus Collection and Preprocessing

The `collect.py` script was used to gather the English corpus from the **AI4Bharat** dataset, with a token limit of **2 billion tokens**.  

The collected corpus was then preprocessed using the `preprocess.py` script to clean(including removing lines containing english), segment, deduplicate, and split the data into training, validation, and test sets.

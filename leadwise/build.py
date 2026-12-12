"""Reproduce the data, model, test predictions and report with one command."""

from . import evaluate, generate, train

if __name__ == "__main__":
    generate.main()
    train.main()
    evaluate.main()

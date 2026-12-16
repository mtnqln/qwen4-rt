import sys

from turboqwen.utils.load_layer import load_layer


def inspect_layer():
    layer_number = sys.argv[2]
    model_dir = sys.argv[1]
    weights = load_layer(model_dir=model_dir,i=layer_number)
    for name,tensor in weights.items():
        print(f"{name} | mean={tensor.mean()} std={tensor.std()} => {tensor}\n\n")


if __name__=="__main__":
    inspect_layer()

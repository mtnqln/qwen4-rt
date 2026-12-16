from turboqwen.utils.load_layer import load_config


class Qwen4:
    def __init__(self,model_dir):
        self.cfg = load_config(model_dir)

    def forward(self,input_ids)

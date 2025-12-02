def set_weights(model, state_dict):
    model.load_state_dict(state_dict)

def get_weights(model):
    return {k: v.clone() for k, v in model.state_dict().items()}
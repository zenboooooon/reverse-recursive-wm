from axes_gru import Dynamics


def replace_dynamics(e, *, no_dyn_history=False):
    if no_dyn_history:
        e.dyn_history = None
    del e.dyn
    e.gru_only = True
    e.residual = False
    e.long_gru = Dynamics(getattr(e, "tics", 4))

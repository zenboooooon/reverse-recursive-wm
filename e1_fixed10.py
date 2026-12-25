def normalize(a):
    return (a.float() / a.new_tensor([50, 50, 8192, 255]).float()).flatten(-2)

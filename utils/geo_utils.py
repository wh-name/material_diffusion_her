def evaluate_structure(structure_dict):
    """评估生成结构的性能（此处为模拟）"""
    dg_h = structure_dict['delta_g_h']
    stability = structure_dict['stability'] > 0.7
    synthesizable = structure_dict['synthesizability'] > 0.7
    return dg_h, stability, synthesizable
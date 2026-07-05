import argparse


def test_d1_eval_loader_selection_prefers_train_when_eval_on_train():
    from scripts.train_eval_selection import d1_effective_val_ratio, select_d1_eval_loaders

    train_loader = object()
    val_loader = object()
    args = argparse.Namespace(eval_on_train=True, val_ratio=0.02)

    full_eval_loader, selected_loader = select_d1_eval_loaders(train_loader, val_loader, args)

    assert d1_effective_val_ratio(args) == 0.0
    assert full_eval_loader is train_loader
    assert selected_loader is train_loader


def test_d1_eval_loader_selection_uses_val_by_default():
    from scripts.train_eval_selection import d1_effective_val_ratio, select_d1_eval_loaders

    train_loader = object()
    val_loader = object()
    args = argparse.Namespace(eval_on_train=False, val_ratio=0.02)

    full_eval_loader, selected_loader = select_d1_eval_loaders(train_loader, val_loader, args)

    assert d1_effective_val_ratio(args) == 0.02
    assert full_eval_loader is None
    assert selected_loader is val_loader

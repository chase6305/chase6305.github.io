import sys


def inspect_usd():
    from isaaclab.app import AppLauncher

    print("python", sys.executable, flush=True)
    launcher = AppLauncher(headless=True)
    app = launcher.app
    try:
        print("app ready", flush=True)
        import omni.usd as usd

        print("module", getattr(usd, "__file__", None), flush=True)
        print("class exported", hasattr(usd, "UsdContext"), flush=True)
        context = usd.get_context()
        if context is None:
            raise RuntimeError("get_context returned None")
        print("context type", type(context), flush=True)
        print("stage present", context.get_stage() is not None, flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    inspect_usd()

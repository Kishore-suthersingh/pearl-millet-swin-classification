"""Download the cited Roboflow Pearl Millet project (leaf-chalmers/pearl-millet-il2bp)."""
import os


def download(api_key: str, out_dir: str, workspace: str = "leaf-chalmers",
             project: str = "pearl-millet-il2bp", version: int = 1, fmt: str = "folder") -> str:
    """Download one version of the Roboflow project into ``out_dir``.

    The project is a classification dataset, so only classification formats
    (``folder``, ``multiclass``) are accepted by the API.
    """
    from roboflow import Roboflow

    os.makedirs(out_dir, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    ds = rf.workspace(workspace).project(project).version(version).download(fmt, location=out_dir,
                                                                            overwrite=True)
    return ds.location

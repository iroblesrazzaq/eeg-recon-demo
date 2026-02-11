def test_streamlit_ui_import_smoke() -> None:
    import eeg_recon_demo.ui as ui

    assert callable(ui.main)

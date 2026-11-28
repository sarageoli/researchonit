#!/usr/bin/env python3
"""
Simple test script to verify the manifest manager functionality.
"""

import json
from pathlib import Path
from scripts.manifest_manager import ManifestManager, ManifestEntry

def test_manifest_manager(tmp_path):
    """Test the manifest manager with basic operations."""
    print("Testing ManifestManager...")
    
    manifest_path = tmp_path / "test_manifest.json"

    # Create a new manager
    manager = ManifestManager(manifest_path)
    print("✓ Created new ManifestManager")

    # Add an entry
    entry = manager.add_entry(
        source="/path/to/document.pdf",
        source_type="file",
        title="Test Document"
    )
    print("✓ Added entry to manifest")

    # Check initial status
    assert entry.get_parse_status() == "not_started", "Parse should start as not_started"
    print("✓ Initial parse status is 'not_started'")

    # Mark parse as in progress
    entry.mark_parse_in_progress()
    assert entry.get_parse_status() == "in_progress", "Parse should be in_progress"
    print("✓ Marked parse as in_progress")

    # Mark parse as completed
    entry.mark_parse_completed(
        output_path="/path/to/document.json",
        content_hash="abc123def456"
    )
    assert entry.is_parse_completed(), "Parse should be completed"
    print("✓ Marked parse as completed")

    # Check content hash
    assert entry.get_parse_content_hash() == "abc123def456", "Content hash should match"
    print("✓ Content hash stored correctly")

    # Test embedding stage
    entry.mark_embed_in_progress()
    assert entry.get_embed_status() == "in_progress", "Embed should be in_progress"
    print("✓ Marked embed as in_progress")

    entry.mark_embed_completed(
        content_hash="abc123def456",
        chunks_count=42,
        collection="scientific_chunks"
    )
    assert entry.is_embed_completed(), "Embed should be completed"
    print("✓ Marked embed as completed")

    # Test summarization stage
    assert not entry.is_summary_completed("structured_full"), "Summary should not be completed yet"
    print("✓ Summary not completed initially")

    entry.mark_summary_in_progress("structured_full")
    assert entry.get_summary_status("structured_full") == "in_progress"
    print("✓ Marked summary as in_progress")

    entry.mark_summary_completed("structured_full", collection="document_summaries")
    assert entry.is_summary_completed("structured_full"), "Summary should be completed"
    print("✓ Marked summary as completed")

    # Test multiple summaries
    entry.mark_summary_completed("brief", collection="document_summaries")
    summaries = entry.get_all_summaries()
    assert len(summaries) == 2, "Should have 2 summaries"
    print(f"✓ Multiple summaries tracked: {len(summaries)} summaries")

    # Save and reload
    manager.save()
    print("✓ Saved manifest")

    manager2 = ManifestManager(manifest_path)
    assert len(manager2.entries) == 1, "Should load 1 entry"
    print("✓ Loaded manifest successfully")

    reloaded_entry = manager2.entries[0]
    assert reloaded_entry.is_parse_completed(), "Reloaded entry should have parse completed"
    assert reloaded_entry.is_embed_completed(), "Reloaded entry should have embed completed"
    assert reloaded_entry.is_summary_completed("structured_full"), "Reloaded entry should have structured_full summary"
    print("✓ Reloaded entry states verified")

    # Test querying
    pending_parse = manager2.get_pending_parse()
    assert len(pending_parse) == 0, "Should have no pending parse"
    print("✓ Pending parse query works")

    pending_embed = manager2.get_pending_embed()
    assert len(pending_embed) == 0, "Should have no pending embed"
    print("✓ Pending embed query works")

    pending_summarize = manager2.get_pending_summarize("technical")
    assert len(pending_summarize) == 1, "Should have 1 pending 'technical' summarize"
    print("✓ Pending summarize query works")

    print("\n✅ All tests passed!")


def test_legacy_json_manifest_is_imported_once(tmp_path):
    legacy = tmp_path / 'manifest.json'
    legacy.write_text(json.dumps([{'source': '/bib/a.pdf', 'source_type': 'file', 'title': 'a'},
                                  {'source': '/bib/b.pdf', 'source_type': 'file', 'title': 'b'}]), encoding='utf-8')
    manager = ManifestManager(legacy)
    assert [e.title for e in manager.entries] == ['a', 'b'] and manager.db_path == tmp_path / 'manifest.db'
    manager.entries[0].mark_parse_completed('/out/a/processed/document.json', 'h')
    manager.save()
    legacy.write_text('[]', encoding='utf-8')  # not re-imported: the catalog is now the source of truth
    reloaded = ManifestManager(legacy)
    assert [e.title for e in reloaded.entries] == ['a', 'b'] and reloaded.entries[0].is_parse_completed()
    assert reloaded.catalog.source_for_doc('a')['title'] == 'a'


def test_two_processes_do_not_overwrite_each_other(tmp_path):
    path = tmp_path / 'catalog.db'
    setup = ManifestManager(path)
    setup.add_entry('/bib/a.pdf', 'file', 'a')
    setup.add_entry('/bib/b.pdf', 'file', 'b')
    setup.save()
    first, second = ManifestManager(path), ManifestManager(path)
    first.entries[0].mark_parse_completed('/out/a/processed/document.json', 'ha')
    second.entries[1].mark_parse_completed('/out/b/processed/document.json', 'hb')
    first.save()
    second.save()  # only b changed in this manager, so a's update survives
    final = ManifestManager(path)
    assert [e.is_parse_completed() for e in final.entries] == [True, True]

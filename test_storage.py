from csv_storage import migrate_existing_data

df = migrate_existing_data()

print("\n===== MIGRATED DATA PREVIEW =====")
print(df.to_string(index=False))

print("\nColumns:")
print(df.columns.tolist())

print("\nTotal records:", len(df))
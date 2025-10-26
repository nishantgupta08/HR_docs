import pyarrow as pa

# Read Arrow stream (works for your files)
with pa.ipc.open_stream('hf_dataset/train/data-00000-of-00001.arrow') as reader:
    table = reader.read_all()
    
    # Convert to pandas for easy viewing
    df = table.to_pandas()

    import pdb 
    pdb.set_trace()
    print(df.head())
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
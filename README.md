# amrfinder_extended
a tool to do amr analysis based on the output of amrfinderPLUS

## Example

Run from this directory, replacing the input paths with your own:

```bash
python amrfinder_analysis_script.py amrfinder \
  --input path/to/amrfinder_output \
  --host-file path/to/groups.tsv \
  --output output \
  --class --element --subclass
```

The input can be a TSV file or a directory of TSV files. The grouping file
must have two columns: sample ID and group. Sample IDs must match the input
filenames without their `.tsv` extensions. 

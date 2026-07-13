import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from typing import Optional
import os
import re
from data.common import residue_constants
from data.common.protein import Protein
from Bio.PDB import PDBParser, PDBIO




PDB_CHAIN_IDS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
PDB_MAX_CHAINS = len(PDB_CHAIN_IDS)  # := 62.



def atom37_to_pdb(
        save_to: str,
        atom_positions: np.ndarray,
        aatype: Optional[np.ndarray] = None,
        b_factors: Optional[np.ndarray] = None,
        chain_index: Optional[np.ndarray] = None,
        residue_index: Optional[np.ndarray] = None,
        overwrite: bool = False,
        no_indexing: bool = True,
):
    # configure save path
    if overwrite:
        max_existing_idx = 0
    else:
        file_dir = os.path.dirname(save_to)
        file_name = os.path.basename(save_to).strip('.pdb')
        if not os.path.exists(file_dir):
            os.makedirs(file_dir, exist_ok=True)

        existing_files = [x for x in os.listdir(file_dir) if file_name in x]
        max_existing_idx = max([
                                   int(re.findall(r'_(\d+).pdb', x)[0]) for x in existing_files if
                                   re.findall(r'_(\d+).pdb', x)
                                   if re.findall(r'_(\d+).pdb', x)] + [0])
    if not no_indexing:
        save_to = save_to.replace('.pdb', '') + f'_{max_existing_idx + 1}.pdb'
    else:
        save_to = save_to

    with open(save_to, 'w') as f:
        if atom_positions.ndim == 4:
            for mi, pos37 in enumerate(atom_positions):
                atom_mask = np.sum(np.abs(pos37), axis=-1) > 1e-7
                prot = protein_with_default_params(
                    pos37, atom_mask, aatype=aatype, b_factors=b_factors,
                    chain_index=chain_index, residue_index=residue_index
                )
                pdb_str = to_pdb(prot, model=mi + 1, add_end=False)
                f.write(pdb_str)
        elif atom_positions.ndim == 3:
            # if isinstance(atom_positions, torch.Tensor):
            #     atom_positions = atom_positions.detach().cpu().numpy()
            atom_mask = np.sum(np.abs(atom_positions), axis=-1) > 1e-7
            prot = protein_with_default_params(
                atom_positions, atom_mask, aatype=aatype, b_factors=b_factors,
                chain_index=chain_index, residue_index=residue_index
            )
            pdb_str = to_pdb(prot, model=1, add_end=False)
            f.write(pdb_str)
        else:
            raise ValueError(f'Invalid positions shape {atom_positions.shape}')
        f.write('END')

    return save_to


def protein_with_default_params(
        atom_positions: np.ndarray,
        atom_mask: np.ndarray,
        aatype: Optional[np.ndarray] = None,
        b_factors: Optional[np.ndarray] = None,
        chain_index: Optional[np.ndarray] = None,
        residue_index: Optional[np.ndarray] = None,
):
    assert atom_positions.ndim == 3
    assert atom_positions.shape[-1] == 3
    assert atom_positions.shape[-2] == 37
    n = atom_positions.shape[0]
    sqz = lambda x: np.squeeze(x) if x.shape[0] == 1 and len(x.shape) > 1 else x

    residue_index = np.arange(n) + 1 if residue_index is None else sqz(residue_index)
    chain_index = np.zeros(n) if chain_index is None else sqz(chain_index)
    b_factors = np.zeros([n, 37]) if b_factors is None else sqz(b_factors)
    aatype = np.zeros(n, dtype=int) if aatype is None else sqz(aatype)

    return Protein(
        atom_positions=atom_positions,
        atom_mask=atom_mask,
        aatype=aatype,
        residue_index=residue_index,
        chain_index=chain_index,
        b_factors=b_factors
    )


def _chain_end(atom_index, end_resname, chain_name, residue_index) -> str:
  chain_end = 'TER'
  return (f'{chain_end:<6}{atom_index:>5}      {end_resname:>3} '
          f'{chain_name:>1}{residue_index:>4}')


def to_pdb(prot: Protein, model=1, add_end=True) -> str:
    """Converts a `Protein` instance to a PDB string.

    Args:
      prot: The protein to convert to PDB.

    Returns:
      PDB string.
    """
    restypes = residue_constants.restypes + ['X']
    res_1to3 = lambda r: residue_constants.restype_1to3.get(restypes[r], 'UNK')
    atom_types = residue_constants.atom_types

    pdb_lines = []

    atom_mask = prot.atom_mask
    aatype = prot.aatype
    atom_positions = prot.atom_positions
    residue_index = prot.residue_index.astype(int)
    chain_index = prot.chain_index.astype(int)
    b_factors = prot.b_factors

    if np.any(aatype > residue_constants.restype_num):
        raise ValueError('Invalid aatypes.')

    # Construct a mapping from chain integer indices to chain ID strings.
    chain_ids = {}
    for i in np.unique(chain_index):  # np.unique gives sorted output.
        if i >= PDB_MAX_CHAINS:
            raise ValueError(
                f'The PDB format supports at most {PDB_MAX_CHAINS} chains.')
        chain_ids[i] = PDB_CHAIN_IDS[i]

    pdb_lines.append(f'MODEL     {model}')
    atom_index = 1
    last_chain_index = chain_index[0]
    # Add all atom sites.
    for i in range(aatype.shape[0]):
        # Close the previous chain if in a multichain PDB.
        if last_chain_index != chain_index[i]:
            pdb_lines.append(_chain_end(
                atom_index, res_1to3(aatype[i - 1]), chain_ids[chain_index[i - 1]],
                residue_index[i - 1]))
            last_chain_index = chain_index[i]
            atom_index += 1  # Atom index increases at the TER symbol.

        res_name_3 = res_1to3(aatype[i])
        for atom_name, pos, mask, b_factor in zip(
                atom_types, atom_positions[i], atom_mask[i], b_factors[i]):
            if mask < 0.5:
                continue

            # skip CB for GLY
            if res_name_3 == 'GLY' and atom_name == 'CB':
                continue

            record_type = 'ATOM'
            name = atom_name if len(atom_name) == 4 else f' {atom_name}'
            alt_loc = ''
            insertion_code = ''
            occupancy = 1.00
            element = atom_name[0]  # Protein supports only C, N, O, S, this works.
            charge = ''
            # PDB is a columnar format, every space matters here!
            atom_line = (f'{record_type:<6}{atom_index:>5} {name:<4}{alt_loc:>1}'
                         f'{res_name_3:>3} {chain_ids[chain_index[i]]:>1}'
                         f'{residue_index[i]:>4}{insertion_code:>1}   '
                         f'{pos[0]:>8.3f}{pos[1]:>8.3f}{pos[2]:>8.3f}'
                         f'{occupancy:>6.2f}{b_factor:>6.2f}          '
                         f'{element:>2}{charge:>2}')
            pdb_lines.append(atom_line)
            atom_index += 1

    # Close the final chain.
    pdb_lines.append(_chain_end(atom_index, res_1to3(aatype[-1]),
                                chain_ids[chain_index[-1]], residue_index[-1]))
    pdb_lines.append('ENDMDL')
    if add_end:
        pdb_lines.append('END')

    # Pad all lines to 80 characters.
    pdb_lines = [line.ljust(80) for line in pdb_lines]
    return '\n'.join(pdb_lines) + '\n'  # Add terminating newline.





def update_mol_coordinates(mol, coordinates, use_mmff=True):
    """
    Update the atomic coordinates of an RDKit molecule.

    Parameters:
    - mol: RDKit Mol object to update.
    - coordinates: List or numpy array of atomic coordinates for the molecule.

    Returns:
    - updated_mol: RDKit Mol object with updated coordinates.
    """
    mol = Chem.RWMol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())

    for i in range(mol.GetNumAtoms()):
        if isinstance(coordinates, np.ndarray):
            # If coordinates is a NumPy array, convert each point to Point3D
            point = Point3D(float(coordinates[i][0]), float(coordinates[i][1]), float(coordinates[i][2]))
        else:
            # If coordinates is a list, assume it's already in the correct format
            point = Point3D(coordinates[i][0], coordinates[i][1], coordinates[i][2])
        conf.SetAtomPosition(i, point)

    mol.RemoveAllConformers()
    mol.AddConformer(conf)

    # Optimize the conformation using UFF
    if use_mmff:
        AllChem.MMFFOptimizeMolecule(mol)
    else:
        AllChem.UFFOptimizeMolecule(mol)

    return mol


def read_mol_from_sdf(filename):
    """
    Read a molecule from an SDF file.

    Parameters:
    - filename: Name of the SDF file to read.

    Returns:
    - mol: RDKit Mol object, or None if reading fails.
    """
    try:
        suppl = Chem.SDMolSupplier(filename)
        mol = next(suppl)
        if mol is None:
            raise ValueError(f"No molecule found in SDF file: {filename}")
        return mol
    except Exception as e:
        print(f"Error reading molecule from SDF file: {e}")
        return None


def save_mols_to_sdf(mol_list, filename):
    """
    Save a list of RDKit molecules to an SDF file.

    Parameters:
    - mol_list: List of RDKit Mol objects.
    - filename: Name of the SDF file to save.

    Returns:
    - filename: Name of the saved SDF file.
    """
    try:
        with Chem.SDWriter(filename) as writer:
            for mol in mol_list:
                writer.write(mol)
        return filename
    except Exception as e:
        print(f"Error writing molecules to SDF file: {e}")
        return None



# def save_atom_type_coords_to_sdf(atom_types, coords):
#
#     pass



def save_atom_type_coords_to_sdf(atom_types, coords, sdf_filename):
    """
    Save atom types and coordinates to SDF files.

    Parameters:
    - atom_types: List of atomic numbers.
    - coords: List or numpy array of atomic coordinates.
    - sdf_filename: Name of the SDF file to save.
    """
    # Create an RDKit molecule
    atom_types = [int(x) for x in atom_types]

    mol = Chem.RWMol()
    conf = Chem.Conformer(len(atom_types))
    pt = Chem.GetPeriodicTable()

    for i, (atom_num, coord) in enumerate(zip(atom_types, coords)):
        atom_symbol = pt.GetElementSymbol(atom_num)
        atom = Chem.Atom(atom_symbol)
        mol.AddAtom(atom)
        point = Point3D(float(coord[0]), float(coord[1]), float(coord[2]))
        conf.SetAtomPosition(i, point)

    mol.AddConformer(conf)
    mol = mol.GetMol()

    # # Optimize the conformation using UFF
    # AllChem.UFFOptimizeMolecule(mol)

    # Save to SDF file
    with Chem.SDWriter(sdf_filename) as writer:
        writer.write(mol)



def save_atom_type_coords_to_pdb(atom_types, coords, pdb_filename):
    """
        Save atom types and coordinates to PDB files.

        Parameters:
        - atom_types: List of atomic numbers.
        - coords: List or numpy array of atomic coordinates.
        - pdb_filename: Name of the PDB file to save.
        """
    # Create an RDKit molecule

    atom_types = [int(x) for x in atom_types]
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(atom_types))
    pt = Chem.GetPeriodicTable()

    for i, (atom_num, coord) in enumerate(zip(atom_types, coords)):
        atom_symbol = pt.GetElementSymbol(atom_num)
        atom = Chem.Atom(atom_symbol)
        mol.AddAtom(atom)
        point = Point3D(float(coord[0]), float(coord[1]), float(coord[2]))
        conf.SetAtomPosition(i, point)

    mol.AddConformer(conf)
    mol = mol.GetMol()

    # # Optimize the conformation using UFF
    # AllChem.UFFOptimizeMolecule(mol)

    # Save to PDB file
    with Chem.PDBWriter(pdb_filename) as writer:
        writer.write(mol)


def sdf_to_pdb(sdf_file, pdb_file):
    mol = Chem.MolFromMolFile(sdf_file)
    mol = Chem.AddHs(mol, addCoords=True)
    Chem.MolToPDBFile(mol, pdb_file)


def merge_pdb_files(protein_file, ligand_file, output_file):
    # Initialize PDB parser
    parser = PDBParser(QUIET=True)

    # Read protein and ligand structures
    protein_structure = parser.get_structure('protein', protein_file)
    ligand_structure = parser.get_structure('ligand', ligand_file)

    # Get the first model from each structure
    protein_model = protein_structure[0]
    ligand_model = ligand_structure[0]

    # Add each chain from the ligand model to the protein model
    for chain in ligand_model:
        protein_model.add(chain)

    # Save the merged structure
    io = PDBIO()
    io.set_structure(protein_structure)
    io.save(output_file)




# atom_types = ['C', 'O', 'N', 'H']
# coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
# save_atom_type_coords_to_sdf(atom_types, coords, 'ceshi.sdf')
